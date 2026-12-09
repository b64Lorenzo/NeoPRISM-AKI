"""Pluggable label sources: external, creatinine, external_override, consensus."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from src.preprocessing.inputsModel.clinical_labels import (
    ClinicalLabelConfig,
    derive_labels,
    select_operation_results,  # noqa: F401 — keep the legacy module re-export
)
from src.preprocessing.inputsModel.labels import parse_label
from src.preprocessing.inputsModel.outcomes import (
    EpisodeEvidence,
    OutcomeConfig,
    RecordedOutcomes,
    assess_outcomes,
    load_episode_evidence,
    normalize_outcome,
    select_recorded_outcomes,
)
from src.preprocessing.operation_metadata import load_operation_windows


@dataclass(frozen=True)
class LabelSettings:
    source: str = 'external'  # external, creatinine, external_override, consensus
    csv_path: Path | None = None
    column: str = 'aki_label'
    kind: str = 'binary'
    clinical: ClinicalLabelConfig = field(default_factory=ClinicalLabelConfig)
    outcomes: OutcomeConfig = field(default_factory=OutcomeConfig)


UNKNOWN = {'', 'unknown', 'undetermined', 'na', 'n/a', 'none', 'null', '?'}
EVIDENCE_UNKNOWN = UNKNOWN | {'nan'}
EVIDENCE_TAGS = {'scr', 'urine_output', 'either', 'both'}


def _read_evidence(path: Path | None, patients: list[str]) -> dict[str, str]:
    """Read reviewed, patient-level modality tags without inferring adequacy."""
    result = {patient: 'unknown' for patient in patients}
    if path is None or not path.is_file():
        return result
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)):
            raise ValueError('Evidence CSV requires unique headers')
        if 'aki_evidence' not in headers:
            return result
        if 'patient_id' not in headers:
            raise ValueError('Evidence CSV requires patient_id and aki_evidence')
        seen: dict[str, str] = {}
        for row in reader:
            patient = (row['patient_id'] or '').strip()
            if not patient:
                raise ValueError('Missing patient_id in reviewed evidence CSV')
            raw = (row['aki_evidence'] or '').strip().casefold()
            tag = 'unknown' if raw in EVIDENCE_UNKNOWN else raw
            if tag != 'unknown' and tag not in EVIDENCE_TAGS:
                raise ValueError('Invalid AKI evidence tag; expected scr, urine_output, either, both, or unknown')
            previous = seen.get(patient)
            if previous is not None and previous != tag:
                raise ValueError('Conflicting reviewed AKI evidence tags for one patient')
            seen[patient] = tag
            if patient in result:
                result[patient] = tag
    return result



def _outcome(raw: str, kind: str) -> dict:
    """Parse an external binary label or KDIGO stage into outcome fields."""
    value = raw.strip()
    if kind == 'kdigo_stage':
        if value.casefold() in UNKNOWN:
            stage = None
        elif value in {'0', '1', '2', '3'}:
            stage = int(value)
        else:
            raise ValueError(f'Invalid stage {value!r}')
        binary = None if stage is None else (1 if stage > 0 else -1)
    elif kind == 'binary':
        # A binary result is not an ordinal severity stage.
        stage = None
        binary = parse_label(value, 'binary')
    else:
        raise ValueError('labels.kind must be binary or kdigo_stage')
    determined = stage is not None or binary is not None
    return {
        'stage': stage,
        'binary_label': binary,
        'status': 'determined' if determined else 'unknown',
        'reason': 'external_adjudicated' if determined else 'no_external_label',
    }


def _unknown(reason: str) -> dict:
    """Create an unresolved outcome record with the supplied reason."""
    return {'stage': None, 'binary_label': None, 'status': 'unknown', 'reason': reason}


def _with_binary(result: dict) -> dict:
    """Normalize signed/recorded renal targets without inventing severity."""
    return normalize_outcome(result)


def _read_external(extracted_dir: Path, patients: list[str], settings: LabelSettings):
    """Read patient-level or operation-keyed labels from the configured CSV."""
    if settings.csv_path is None or not settings.csv_path.is_file():
        raise FileNotFoundError(
            f'External label CSV required by source={settings.source}: {settings.csv_path}. '
            'Use labels.source=creatinine to derive provisional labels from extracted measurements.'
        )
    if settings.kind not in {'binary', 'kdigo_stage'}:
        raise ValueError('labels.kind must be binary or kdigo_stage')

    patient_labels = {}
    operation_labels: dict[str, dict[int, dict[str, str | int | None]]] = {}
    windows = {}
    requested = set(patients)
    with settings.csv_path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)):
            raise ValueError('External label CSV requires unique headers')
        if not {'patient_id', settings.column}.issubset(headers):
            raise ValueError(f'External CSV requires patient_id and {settings.column}')
        operation_keyed = 'operation_id' in headers
        if operation_keyed:
            if not (extracted_dir / 'operations.csv').is_file():
                raise ValueError('External operation labels require authoritative operations.csv episode metadata')
            windows = load_operation_windows(extracted_dir, patients)

        seen_operation_keys = set()
        for row in reader:
            pid = (row['patient_id'] or '').strip()
            if not pid:
                raise ValueError('Missing patient_id in external labels')
            outcome = _outcome(row[settings.column] or '', settings.kind)
            if operation_keyed:
                raw_id = (row['operation_id'] or '').strip()
                if re.fullmatch(r'[1-9][0-9]*', raw_id) is None:
                    raise ValueError(f'Invalid operation_id in external labels for {pid}')
                operation_id = int(raw_id)
                key = (pid, operation_id)
                if key in seen_operation_keys:
                    raise ValueError(f'Duplicate patient/operation label key: {pid}/{operation_id}')
                seen_operation_keys.add(key)
                if pid in requested:
                    valid_ids = {window.operation_id for window in windows[pid]}
                    if operation_id not in valid_ids:
                        raise ValueError(f'Unknown operation_id {operation_id} for patient {pid}')
                    operation_labels.setdefault(pid, {})[operation_id] = {
                        **outcome, 'operation_id': operation_id,
                    }
            else:
                if pid in patient_labels:
                    raise ValueError(f'Duplicate patient_id in external labels: {pid}')
                patient_labels[pid] = outcome
    return patient_labels, operation_labels, operation_keyed, windows


def _select_operations(mapping: dict[int, dict], mode: str) -> dict:
    """Use the common independent-target selection policy for every source."""
    return select_recorded_outcomes(mapping, mode)


def _merge_renal(external: dict, clinical: dict, source: str) -> dict:
    """Apply renal override/consensus without altering vital-status evidence."""
    external, clinical = normalize_outcome(external), normalize_outcome(clinical)
    if source == 'external':
        return external
    if source == 'creatinine':
        return clinical
    if source == 'external_override':
        return external if external['B_i'] is not None else clinical
    if external['B_i'] is not None and external['B_i'] == clinical['B_i']:
        chosen = clinical if external['stage'] is None else external
        return {**chosen, 'reason': 'external_and_creatinine_agree',
                'aki_reason': 'external_and_creatinine_agree'}
    return _unknown('missing_or_discordant_labels')


def _record_operation(window, renal: dict, evidence: EpisodeEvidence, options: OutcomeConfig) -> dict:
    """Attach independently recorded mortality and explicit reviewed provenance."""
    renal = normalize_outcome(renal)
    recorded = assess_outcomes(
        window, evidence, aki=renal['B_i'], stage=renal['stage'],
        aki_reason=renal['aki_reason'], stage_reason=renal['aki_stage_reason'],
        mortality_window_hours=options.mortality_window_hours,
    )
    return {**renal, **recorded.as_dict(), 'operation_id': window.operation_id,
            'operation_start_minutes': window.start,
            'operation_end_minutes': window.end,
            'postoperative_end_minutes': window.postoperative_end,
            'preoperative_start_minutes': window.preoperative_start,
            'postoperative_transition_minutes': window.postoperative_transition,
            'transition_status': window.transition_status,
            'admission_start_minutes': window.admission_start_minutes,
            'admission_end_minutes': window.admission_end_minutes,
            'admission_status': window.admission_status,
            'termination': evidence.termination,
            'outcome_evidence_provenance': evidence.provenance,
            'renal_followup_end_minutes': evidence.renal_followup_end_minutes,
            'renal_negative_adequate': evidence.renal_negative_adequate,
            'renal_maximum_ascertained': evidence.renal_maximum_ascertained,
            'verified_death_minutes': evidence.verified_death_minutes,
            'survival_verified_through_minutes': evidence.survival_verified_through_minutes,
            'mortality_window_hours': options.mortality_window_hours}


def resolve_labels(extracted_dir: Path, patients: list[str], settings: LabelSettings):
    """Resolve all episodes before selection, retaining each target's unknowns.

    Patient-only external adjudication remains patient-only: it is never copied
    onto several operations. Reviewed outcome evidence is always operation-keyed.
    """
    if settings.source not in {'external', 'creatinine', 'external_override', 'consensus'}:
        raise ValueError('labels.source must be external, creatinine, external_override, or consensus')
    if settings.source == 'external' and settings.clinical.require_pre_post_creatinine:
        raise ValueError('require_pre_post_creatinine needs a creatinine-derived label source')
    if (settings.source != 'external' and settings.clinical.assessment == 'strict'
            and settings.outcomes.evidence_csv is None):
        raise ValueError(
            'assessment=strict requires outcomes.evidence_csv for creatinine-derived labels'
        )
    external_patient, external_operations, operation_keyed, windows = {}, {}, False, {}
    if settings.source != 'creatinine':
        external_patient, external_operations, operation_keyed, windows = _read_external(
            Path(extracted_dir), patients, settings)
    mode = settings.clinical.postoperative_mode
    if mode in {'first', 'each'} and not operation_keyed and settings.source != 'creatinine':
        requirement = 'first-mode labels' if mode == 'first' else 'Per-operation labels'
        raise ValueError(
            f'{requirement} require an operation_id column in the external label CSV'
        )
    windows = windows or load_operation_windows(Path(extracted_dir), patients)
    reviewed = load_episode_evidence(settings.outcomes.evidence_csv, windows)
    clinical = (derive_labels(
        extracted_dir, patients, settings.clinical, reviewed,
        assessment=settings.clinical.assessment, kind=settings.kind)
        if settings.source != 'external' else {})
    modality = _read_evidence(settings.csv_path, patients)
    results = {}
    for patient in patients:
        operations = {}
        auto = clinical.get(patient, {}).get('operations', {})
        for window in windows[patient]:
            operation_id = window.operation_id
            automatic = auto.get(operation_id, {})
            external = external_operations.get(
                patient, {}
            ).get(operation_id, _unknown('no_external_label'))
            renal = _merge_renal(
                external, automatic or _unknown('no_clinical_label'), settings.source
            )
            operation = _record_operation(
                window, renal, reviewed.get((patient, operation_id), EpisodeEvidence()),
                settings.outcomes,
            )
            raw_observed = automatic.get('aki_observed_stage')
            if settings.source == 'external':
                observed = None
                observed_status = 'not_applicable'
                observed_reason = 'external_adjudication_not_applicable'
                assessment, assessment_provenance = 'not_applicable', 'external_adjudication'
            elif settings.source == 'consensus':
                external_record = normalize_outcome(external)
                automatic_record = normalize_outcome(automatic or _unknown('no_clinical_label'))
                stage_discordant = (
                    external_record['stage'] is not None and raw_observed is not None
                    and external_record['stage'] != raw_observed
                )
                binary_agreement = (
                    external_record['B_i'] is not None
                    and external_record['B_i'] == automatic_record['B_i']
                )
                if stage_discordant:
                    observed = None
                    observed_status = 'suppressed_discordant_consensus'
                    observed_reason = 'discordant_external_stage'
                elif binary_agreement:
                    observed = raw_observed
                    observed_status = automatic.get(
                        'aki_observed_stage_status', 'determined' if observed is not None else 'unknown'
                    )
                    observed_reason = automatic.get(
                        'aki_observed_stage_reason', 'automatic_observed_stage_unavailable'
                    )
                else:
                    observed = None
                    observed_status = 'unknown'
                    observed_reason = 'consensus_not_established'
                assessment = settings.clinical.assessment
                assessment_provenance = f'creatinine_{assessment}_component'
            else:
                observed = raw_observed
                observed_status = automatic.get(
                    'aki_observed_stage_status', 'determined' if observed is not None else 'unknown'
                )
                observed_reason = automatic.get(
                    'aki_observed_stage_reason', 'automatic_observed_stage_unavailable'
                )
                assessment = settings.clinical.assessment
                assessment_provenance = automatic.get(
                    'assessment_provenance', f'creatinine_{assessment}'
                )
                if settings.source == 'external_override':
                    assessment_provenance = f'creatinine_{assessment}_component'
            operation.update(
                aki_observed_stage=observed,
                aki_observed_stage_status=observed_status,
                aki_observed_stage_reason=observed_reason,
                automatic_aki_observed_stage=raw_observed,
                highest_observed_stage=automatic.get('highest_observed_stage'),
                assessment=assessment,
                assessment_provenance=assessment_provenance,
            )
            operations[operation_id] = operation
            if settings.clinical.require_pre_post_creatinine:
                operation['creatinine_pre_post_eligible'] = automatic.get(
                    'creatinine_pre_post_eligible', False
                )
        chosen = select_recorded_outcomes(operations, mode)
        if not operation_keyed and settings.source != 'creatinine':
            renal = _merge_renal(external_patient.get(patient, _unknown('no_external_label')),
                                 clinical.get(patient, _unknown('no_clinical_label')), settings.source)
            intraoperative_death = bool(chosen['operations']) and all(
                row.get('termination') == 'intraoperative_death'
                for row in chosen['operations'].values()
            )
            recorded = RecordedOutcomes(
                None if intraoperative_death else renal['B_i'], chosen['D_i'],
                None if intraoperative_death else renal['stage'],
                'intraoperative_death_nonassessable' if intraoperative_death else renal['aki_reason'],
                'intraoperative_death_nonassessable' if intraoperative_death else renal['aki_stage_reason'],
                chosen['mortality_reason'])
            chosen = {**chosen, **recorded.as_dict()}
        chosen['assessment'] = (
            'not_applicable' if settings.source == 'external'
            else settings.clinical.assessment
        )
        if settings.source == 'external':
            chosen['assessment_provenance'] = 'external_adjudication'
        elif settings.source in {'external_override', 'consensus'}:
            chosen['assessment_provenance'] = (
                f'creatinine_{settings.clinical.assessment}_component'
            )
        else:
            chosen['assessment_provenance'] = f'creatinine_{settings.clinical.assessment}'
        chosen['aki_observed_stage_status'] = (
            'not_applicable' if settings.source == 'external'
            else 'determined' if chosen.get('aki_observed_stage') is not None
            else 'unknown'
        )
        if chosen['aki_observed_stage_status'] == 'unknown':
            chosen['aki_observed_stage_reason'] = 'observed_stage_unavailable_or_suppressed'
        chosen['selected_outcome_availability'] = (
            'available' if any(chosen.get(key) is not None for key in (
                'aki_label', 'mortality_label', 'favourable_label', 'aki_stage',
                'aki_observed_stage',
            )) else 'unknown'
        )
        chosen['selection_policy'] = {
            'first': 'first indexed chronological operation',
            'last': 'last indexed operation',
            'each': 'per-operation outcomes',
            'combined': 'conservative all-operation combination',
        }[mode]
        results[patient] = {**chosen, 'aki_evidence': modality[patient]}
    return results
