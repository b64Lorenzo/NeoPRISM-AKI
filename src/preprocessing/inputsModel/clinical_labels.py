"""Research-only operation-specific creatinine AKI outcome derivation.

Only serum-creatinine staging is automated here. Urine-output staging requires
validated interval coverage and is deliberately not inferred from spot readings.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

from src.preprocessing.operation_metadata import OperationWindow, load_operation_windows
from src.preprocessing.plotting.data import load_observations
from src.preprocessing.plotting.selection import ParameterInfo


@dataclass(frozen=True)
class ClinicalLabelConfig:
    creatinine_parameter_id: str | None = None
    creatinine_unit: str | None = None
    baseline_strategy: str | None = None
    window_hours: float | None = None
    threshold_profile: str | None = None
    include_intraoperative_baseline: bool = False
    require_baseline: bool = True
    postoperative_mode: str = 'last'
    require_pre_post_creatinine: bool = False
    baseline_scope: str = 'local_preoperative'
    baseline_lookback_hours: float | None = None
    allow_previous_postoperative_reference: bool = False
    assessment: str = 'provisional'

    def validate(self, *, require_window: bool | None = None) -> None:
        """Require explicit mappings, and a window when the selected target needs one."""
        if self.assessment not in {'provisional', 'strict'}:
            raise ValueError('labels.assessment must be provisional or strict for creatinine labels')
        if require_window is None:
            require_window = self.assessment == 'strict'
        required: tuple[str, ...] = (
            'creatinine_parameter_id', 'creatinine_unit', 'baseline_strategy',
            'threshold_profile',
        )
        if require_window:
            required += ('window_hours',)
        for name in required:
            value = getattr(self, name)
            if value is None or (isinstance(value, str) and not value.strip()):
                raise ValueError(f'clinical_aki.{name} is required for clinical derivation')
        if self.postoperative_mode not in {'first', 'last', 'each', 'combined'}:
            raise ValueError('Invalid postoperative_mode; choose first, last, each, or combined')
        if self.baseline_strategy not in {'preoperative_last', 'preoperative_min', 'previous_lowest'}:
            raise ValueError('Invalid baseline_strategy')
        if self.baseline_scope not in {'local_preoperative', 'pre_operation_lookback'}:
            raise ValueError('baseline_scope must be local_preoperative or pre_operation_lookback')
        lookback = self.baseline_lookback_hours
        if lookback is not None and (
            isinstance(lookback, bool) or not math.isfinite(lookback) or lookback <= 0
        ):
            raise ValueError('baseline_lookback_hours must be positive and finite')
        if self.baseline_scope == 'pre_operation_lookback' and lookback is None:
            raise ValueError(
                'baseline_lookback_hours is required for baseline_scope = pre_operation_lookback'
            )
        if type(self.allow_previous_postoperative_reference) is not bool:
            raise ValueError('allow_previous_postoperative_reference must be true or false')
        if self.threshold_profile not in {'neonatal_2017', 'kdigo_2012'}:
            raise ValueError('Invalid threshold_profile')
        window_hours = self.window_hours
        if window_hours is not None and (
            isinstance(window_hours, bool) or not math.isfinite(window_hours) or window_hours <= 0
        ):
            raise ValueError('window_hours must be positive and finite')
        if require_window and window_hours is None:
            raise ValueError('window_hours must be positive and finite')
        creatinine_unit = self.creatinine_unit
        if creatinine_unit is None:
            raise ValueError('clinical_aki.creatinine_unit is required for clinical derivation')
        _mg_dl(1, creatinine_unit)


def _creatinine_unit_key(unit: str) -> str:
    """Normalize supported source-unit spellings without assuming conversions."""
    normalized = unit.lower().replace('µ', 'u').replace('μ', 'u').replace(' ', '')
    if normalized in ('umol/l', 'umol/liter', 'umol/litre'):
        return 'umol/l'
    if normalized in ('mg/dl', 'mg/dl.'):
        return 'mg/dl'
    raise ValueError(f'Unsupported creatinine unit: {unit!r}; choose umol/L or mg/dL')


def _mg_dl(value: float, unit: str) -> float:
    """Convert an explicitly configured creatinine unit to the staging unit."""
    return value / 88.4 if _creatinine_unit_key(unit) == 'umol/l' else value


@dataclass(frozen=True)
class CreatinineReading:
    """A converted reading retaining the source context needed for audit."""

    timestamp: float | None
    value_mg_dl: float
    original_value: float
    unit: str
    phase: str
    operation_id: int | None
    source_field: str
    value_origin: str


@dataclass(frozen=True)
class ReferenceSelection:
    """Eligible reference lanes remain separate from original phase ownership."""

    preoperation: tuple[CreatinineReading, ...]
    previous_postoperative: tuple[CreatinineReading, ...]
    intraoperative: tuple[CreatinineReading, ...]
    lower_bound_minutes: float | None
    admission_boundary_status: str
    eligibility_reason: str
    coincident_conflict: bool = False


def _reading_order(reading: CreatinineReading) -> tuple:
    """Stable ordering for coincident rows, independent of file or directory order."""
    return (
        reading.timestamp if reading.timestamp is not None else -math.inf,
        reading.phase,
        reading.operation_id or 0,
        reading.source_field,
        reading.value_mg_dl,
        reading.value_origin,
    )


def _choose_reference(readings, strategy: str):
    """Choose a deterministic initial reference and flag unresolved last-value ties."""
    if not readings:
        return None, False, 'no_eligible_pre_operation_reference'
    by_time = defaultdict(set)
    for reading in readings:
        by_time[reading.timestamp].add(reading.value_mg_dl)
    conflict = any(len(values) > 1 for values in by_time.values())
    if strategy == 'preoperative_last':
        latest_time = max(by_time)
        latest = [reading for reading in readings if reading.timestamp == latest_time]
        if len({reading.value_mg_dl for reading in latest}) > 1:
            return None, True, 'coincident_conflicting_reference_readings'
        selected = min(latest, key=_reading_order)
        return selected, conflict, 'latest_eligible_pre_operation_reference'
    selected = min(readings, key=lambda reading: (reading.value_mg_dl, _reading_order(reading)))
    reason = ('minimum_eligible_pre_operation_reference'
              if strategy == 'preoperative_min'
              else 'initial_previous_lowest_reference')
    return selected, conflict, reason


def _reference_readings(
    window, phases: dict, options: ClinicalLabelConfig,
    operation_windows: tuple[OperationWindow, ...] = (),
) -> ReferenceSelection:
    """Select explicit pre-operation references without changing phase ownership."""
    start = window.start
    lower = None
    admission_status = 'not_applicable_local_preoperative'
    previous_postoperative = []
    preoperation = []
    if options.baseline_scope == 'local_preoperative':
        upper = start if start is not None else 0
        lower = window.preoperative_start
        if lower is None and window.operation_id != 1:
            lower = upper
        preoperation = [
            reading for reading in phases.get('preoperative', ())
            if reading.timestamp is not None and reading.timestamp < upper
            and (lower is None or reading.timestamp >= lower)
            and reading.operation_id in (None, window.operation_id)
        ]
    else:
        if start is None:
            return ReferenceSelection(
                (), (), (), None, 'admission_boundary_unverified', 'operation_start_missing'
            )
        lookback_hours = options.baseline_lookback_hours
        if lookback_hours is None:
            raise ValueError(
                'baseline_lookback_hours is required for baseline_scope = pre_operation_lookback'
            )
        lower = start - 60 * lookback_hours
        admission_start = window.admission_start_minutes
        if window.admission_status == 'verified' and admission_start is not None:
            lower = max(lower, admission_start)
            admission_status = 'verified_admission_start'
        else:
            admission_status = 'admission_boundary_unverified'
        preoperation = [
            reading for reading in phases.get('preoperative', ())
            if reading.timestamp is not None and lower <= reading.timestamp < start
            and reading.operation_id in (None, window.operation_id)
        ]
        if options.allow_previous_postoperative_reference:
            windows_by_id = {episode.operation_id: episode for episode in operation_windows}
            for reading in phases.get('postoperative', ()):
                prior_id = reading.operation_id
                prior = windows_by_id.get(prior_id)
                if (reading.timestamp is None or prior_id is None
                        or prior_id >= window.operation_id or prior is None
                        or prior.end is None or reading.timestamp < prior.end
                        or reading.timestamp >= start):
                    continue
                next_episode = windows_by_id.get(prior_id + 1)
                if next_episode is None or next_episode.start is None:
                    continue
                caps = [cap for cap in (
                    prior.postoperative_end, prior.postoperative_transition,
                    next_episode.start, start,
                ) if cap is not None]
                if caps and reading.timestamp < min(caps):
                    previous_postoperative.append(reading)
        preoperation = [
            reading for reading in preoperation
            if reading.timestamp is not None and reading.timestamp >= lower
        ]
        previous_postoperative = [
            reading for reading in previous_postoperative
            if reading.timestamp is not None and lower <= reading.timestamp < start
        ]

    intraoperative = []
    if options.include_intraoperative_baseline and start is not None and window.end is not None:
        intraoperative = [
            reading for reading in phases.get('intraoperative', ())
            if reading.timestamp is not None and start <= reading.timestamp < window.end
            and reading.operation_id in (None, window.operation_id)
        ]
    preoperation.sort(key=_reading_order)
    previous_postoperative.sort(key=_reading_order)
    intraoperative.sort(key=_reading_order)
    eligible = [*preoperation, *previous_postoperative]
    return ReferenceSelection(
        tuple(preoperation), tuple(previous_postoperative), tuple(intraoperative), lower,
        admission_status,
        'eligible_pre_operation_reference' if eligible else 'no_eligible_pre_operation_reference',
    )


def _observed_stage(
    post: list[CreatinineReading], options: ClinicalLabelConfig,
    baseline_reading: CreatinineReading | None,
):
    """Apply existing creatinine triggers and retain the reference for the strongest trigger."""
    baseline = baseline_reading.value_mg_dl if baseline_reading is not None else None
    absolute_stage_three = 2.5 if options.threshold_profile == 'neonatal_2017' else 4.0
    stage = 0
    highest_reference = None
    highest_timestamp = None
    ordered_post = sorted(post, key=_reading_order)
    for reading in ordered_post:
        timestamp = reading.timestamp
        value = reading.value_mg_dl
        if timestamp is None:
            continue
        reference = baseline
        reference_reading = None
        if options.baseline_strategy == 'previous_lowest':
            previous = [
                earlier for earlier in ordered_post
                if earlier.timestamp is not None and earlier.timestamp < timestamp
            ]
            candidates = ([baseline] if baseline is not None else [])
            candidates.extend(earlier.value_mg_dl for earlier in previous)
            reference = min(candidates) if candidates else None
            if reference is not None:
                matches = ([baseline_reading] if baseline_reading is not None
                           and baseline_reading.value_mg_dl == reference else [])
                matches.extend(earlier for earlier in previous
                               if earlier.value_mg_dl == reference)
                reference_reading = min(matches, key=_reading_order) if matches else None
        elif baseline_reading is not None:
            reference_reading = baseline_reading

        trigger = 0
        trigger_reference = None
        if value >= absolute_stage_three:
            trigger = 3
        elif reference is not None and value >= 3 * reference:
            trigger, trigger_reference = 3, reference_reading
        elif reference is not None and value >= 2 * reference:
            trigger, trigger_reference = 2, reference_reading
        elif reference is not None and value >= 1.5 * reference:
            trigger, trigger_reference = 1, reference_reading

        rise_references = [
            earlier for earlier in ordered_post
            if earlier.timestamp is not None and earlier.timestamp < timestamp
            and 0 < timestamp - earlier.timestamp <= 2880
            and value - earlier.value_mg_dl >= 0.3 - 1e-9
        ]
        if rise_references and trigger < 1:
            trigger = 1
            trigger_reference = min(rise_references, key=lambda reading: (reading.value_mg_dl,
                                                                          _reading_order(reading)))
        if trigger > stage:
            stage = trigger
            highest_reference = trigger_reference
            highest_timestamp = timestamp
    return stage, highest_reference, highest_timestamp


def _assess_operation(
    window: OperationWindow, phases: dict, options: ClinicalLabelConfig, evidence, *,
    assessment: str | None = None, kind: str = 'binary',
    operation_windows: tuple[OperationWindow, ...] = (),
    simple_binary: bool | None = None,
) -> dict:
    """Assess one renal window under separate provisional or strict policies."""
    from src.preprocessing.inputsModel.outcomes import (
        normalize_outcome,
        validate_episode_evidence,
    )

    if simple_binary is not None:
        assessment = 'provisional' if simple_binary else 'strict'
    assessment = assessment or options.assessment
    if assessment not in {'provisional', 'strict'}:
        raise ValueError('assessment must be provisional or strict')
    validate_episode_evidence(window, evidence)
    normalized_phases = {}
    for phase, readings in phases.items():
        normalized_phases[phase] = [
            reading if isinstance(reading, CreatinineReading) else CreatinineReading(
                reading[0], float(reading[1]), float(reading[1]),
                options.creatinine_unit or '', phase, reading[2], '', 'observed',
            )
            for reading in readings
        ]
    phases = normalized_phases
    strategy = options.baseline_strategy or 'preoperative_last'
    selection = _reference_readings(window, phases, options, operation_windows)
    preoperation_references = [*selection.preoperation, *selection.previous_postoperative]
    assessment_references = [*preoperation_references, *selection.intraoperative]
    baseline, baseline_conflict, baseline_reason = _choose_reference(
        assessment_references, strategy
    )
    paired_reference, paired_conflict, paired_reason = _choose_reference(
        preoperation_references, strategy
    )
    result = {
        'operation_id': window.operation_id,
        'stage': None,
        'aki_observed_stage': None,
        'binary_label': None,
        'provenance': window.provenance,
        'postoperative_samples': 0,
        'highest_observed_stage': None,
        'assessment': assessment,
        'assessment_provenance': f'creatinine_{assessment}',
        'baseline_scope': options.baseline_scope,
        'baseline_lookback_hours': options.baseline_lookback_hours,
        'baseline_strategy': options.baseline_strategy,
        'baseline_admission_boundary_status': selection.admission_boundary_status,
        'baseline_eligible_preoperation_reading_count': len(preoperation_references),
        'baseline_eligible_previous_postoperative_reading_count': len(selection.previous_postoperative),
        'baseline_eligibility_reason': baseline_reason,
        'baseline_coincident_conflict': baseline_conflict or paired_conflict,
        'creatinine_pre_post_eligible': False,
        'creatinine_pre_post_eligibility_reason': 'operation_boundary_missing',
    }
    if baseline is not None:
        result.update(
            baseline_mg_dl=baseline.value_mg_dl,
            baseline_reference_mg_dl=baseline.value_mg_dl,
            baseline_reference_original_value=baseline.original_value,
            baseline_reference_unit=baseline.unit,
            baseline_reference_timestamp_minutes=baseline.timestamp,
            baseline_reference_phase=baseline.phase,
            baseline_reference_operation_id=baseline.operation_id,
            baseline_reference_source_field=baseline.source_field,
            baseline_reference_value_origin=baseline.value_origin,
        )
        if baseline.phase == 'intraoperative':
            result['baseline_eligibility_reason'] = 'intraoperative_baseline_selected'
        elif baseline_reason == 'no_eligible_pre_operation_reference':
            result['baseline_eligibility_reason'] = 'no_eligible_pre_operation_reference'
        else:
            result['baseline_eligibility_reason'] = baseline_reason
    elif baseline_conflict:
        result['baseline_eligibility_reason'] = 'coincident_conflicting_reference_readings'

    operation_end = window.end
    if operation_end is None:
        return normalize_outcome({**result, 'reason': 'operation_end_missing'})
    if evidence.termination == 'intraoperative_death':
        return normalize_outcome({**result, 'reason': 'intraoperative_death_nonassessable'})

    window_hours = options.window_hours
    if window_hours is None and (assessment == 'strict' or kind == 'kdigo_stage'):
        raise ValueError('clinical_aki.window_hours is required for strict or ordinal derivation')
    horizon = operation_end + 60 * window_hours if window_hours is not None else None
    if horizon is not None and not math.isfinite(horizon):
        raise ValueError('Renal deadline must be finite')
    transition = getattr(window, 'postoperative_transition', None)
    observation_caps = [cap for cap in (window.postoperative_end, transition) if cap is not None]
    if evidence.verified_death_minutes is not None:
        observation_caps.append(evidence.verified_death_minutes)
    verified_postoperative_end = (
        None if getattr(window, 'transition_status', 'unverified') == 'next_operation_start'
        else window.postoperative_end
    )
    censoring_caps = [cap for cap in (verified_postoperative_end, transition) if cap is not None]
    if assessment == 'strict' and evidence.verified_death_minutes is not None:
        censoring_caps.append(evidence.verified_death_minutes)
    followup_complete = False
    if assessment == 'strict':
        if horizon is None:
            raise ValueError('clinical_aki.window_hours is required for strict clinical derivation')
        ascertainment_end = min([horizon, *censoring_caps])
        followup_complete = (
            evidence.renal_followup_end_minutes is not None
            and evidence.renal_followup_end_minutes >= ascertainment_end
        )
    post = sorted(
        (reading for reading in phases.get('postoperative', ())
         if reading.timestamp is not None and operation_end <= reading.timestamp
         and (horizon is None or reading.timestamp <= horizon)
         and (evidence.renal_followup_end_minutes is None
              or reading.timestamp <= evidence.renal_followup_end_minutes)
         and all(reading.timestamp < cap for cap in observation_caps)
         and reading.operation_id in (None, window.operation_id)),
        key=_reading_order,
    )
    result['postoperative_samples'] = len(post)
    if assessment == 'strict' and evidence.termination != 'live' and (
        window.start is None or not post
    ):
        return normalize_outcome({**result, 'reason': 'operation_termination_unknown'})
    if window.start is None and window.provenance != 'legacy_summary':
        return normalize_outcome({**result, 'reason': 'operation_start_missing'})
    if not post:
        result['creatinine_pre_post_eligibility_reason'] = 'no_postoperative_creatinine_in_window'
        return normalize_outcome({**result, 'reason': 'no_postoperative_creatinine_in_window'})

    paired_is_eligible = (
        window.start is not None and window.end is not None
        and paired_reference is not None and bool(post)
    )
    result['creatinine_pre_post_eligible'] = paired_is_eligible
    if paired_is_eligible:
        result['creatinine_pre_post_eligibility_reason'] = (
            'eligible_pre_operation_reference_and_postoperative_creatinine'
        )
    elif paired_reference is None:
        result['creatinine_pre_post_eligibility_reason'] = paired_reason
    if assessment == 'strict' and evidence.termination != 'live':
        return normalize_outcome({**result, 'reason': 'operation_termination_unknown'})
    observed, trigger_reference, trigger_timestamp = _observed_stage(post, options, baseline)
    result['highest_observed_stage'] = observed
    if trigger_reference is not None:
        result['highest_trigger_reference_mg_dl'] = trigger_reference.value_mg_dl
        result['highest_trigger_reference_timestamp_minutes'] = trigger_reference.timestamp
        result['highest_trigger_reference_phase'] = trigger_reference.phase
        result['highest_trigger_reference_operation_id'] = trigger_reference.operation_id
    result['highest_trigger_observation_timestamp_minutes'] = trigger_timestamp
    observed_target = observed if observed > 0 or baseline is not None else None

    if assessment == 'provisional':
        binary = 1 if observed > 0 else (-1 if baseline is not None else None)
        clinical_maximum = observed if observed == 3 else None
        reason = ('provisional_creatinine_only' if binary is not None
                  else 'no_valid_preoperative_baseline')
        return normalize_outcome({
            **result,
            'stage': clinical_maximum,
            'aki_observed_stage': observed_target,
            'binary_label': binary,
            'reason': reason,
            'aki_stage_reason': (
                'known_stage_three_under_existing_policy'
                if clinical_maximum == 3 else 'maximum_stage_unascertained'
            ),
        })

    negative_adequate = baseline is not None and evidence.renal_negative_adequate is True and followup_complete
    maximum_ascertained = baseline is not None and evidence.renal_maximum_ascertained is True and followup_complete
    binary = 1 if observed > 0 else (-1 if negative_adequate else None)
    stage = (observed if observed == 3 or (maximum_ascertained and binary is not None)
             else None)
    if binary is not None:
        reason = 'creatinine_only'
    elif baseline is None:
        reason = 'no_valid_preoperative_baseline'
    else:
        reason = 'renal_negative_evidence_inadequate'
    return normalize_outcome({**result, 'stage': stage,
                              'aki_observed_stage': observed_target,
                              'binary_label': binary, 'reason': reason,
                              'aki_stage_reason': 'creatinine_only' if stage is not None
                              else 'maximum_stage_unascertained'})


def select_operation_results(mapping: Mapping[int, dict], mode: str) -> dict:
    """Select or explicitly combine normalized operations without changing inputs."""
    from src.preprocessing.inputsModel.outcomes import select_recorded_outcomes

    return select_recorded_outcomes(mapping, mode)


def derive_labels(extracted_dir, patient_ids: list[str], options: ClinicalLabelConfig,
                  evidence: Mapping | None = None, *, simple_binary: bool | None = None,
                  assessment: str | None = None, kind: str = 'binary'):
    """Assess episode-local creatinine under explicit review and target policies."""
    from src.preprocessing.inputsModel.outcomes import EpisodeEvidence

    if kind not in {'binary', 'kdigo_stage'}:
        raise ValueError('kind must be binary or kdigo_stage')
    if simple_binary is not None:
        assessment = 'provisional' if simple_binary else 'strict'
    assessment = assessment or options.assessment
    options.validate(require_window=(assessment == 'strict' or kind == 'kdigo_stage'))
    creatinine_parameter_id = options.creatinine_parameter_id
    creatinine_unit = options.creatinine_unit
    if creatinine_parameter_id is None or creatinine_unit is None:
        raise ValueError('Clinical derivation requires an explicit creatinine mapping and unit')
    evidence = evidence or {}
    catalog = {f'{phase}/{creatinine_parameter_id}': ParameterInfo(
        creatinine_parameter_id, phase, 'numeric', creatinine_unit, (), (), ())
        for phase in ('preoperative', 'intraoperative', 'postoperative')}
    rows, _ = load_observations(extracted_dir, catalog)
    grouped: dict[str, dict[str, list[CreatinineReading]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        if row.numeric_value is not None and row.numeric_value > 0:
            source_unit = getattr(row, 'unit', creatinine_unit)
            if not isinstance(source_unit, str):
                raise ValueError('Creatinine observations and configuration require explicit units')
            if _creatinine_unit_key(source_unit) != _creatinine_unit_key(creatinine_unit):
                raise ValueError(
                    'Extracted creatinine unit does not match configured clinical_aki.creatinine_unit'
                )
            grouped[row.patient_id][row.phase].append(
                CreatinineReading(
                    row.timestamp, _mg_dl(row.numeric_value, source_unit), row.numeric_value,
                    source_unit, row.phase, getattr(row, 'operation_id', None),
                    getattr(row, 'source_field', ''), getattr(row, 'value_origin', 'observed'),
                ))
    windows = load_operation_windows(extracted_dir, patient_ids)
    results = {}
    for patient in patient_ids:
        operations = {}
        patient_windows = windows[patient]
        for window in patient_windows:
            phases = grouped.get(patient, defaultdict(list))
            episode_evidence = evidence.get((patient, window.operation_id), EpisodeEvidence())
            outcome = _assess_operation(
                window, phases, options, episode_evidence, assessment=assessment,
                kind=kind, operation_windows=patient_windows,
            )
            operations[window.operation_id] = outcome
        results[patient] = select_operation_results(operations, options.postoperative_mode)
    return results
