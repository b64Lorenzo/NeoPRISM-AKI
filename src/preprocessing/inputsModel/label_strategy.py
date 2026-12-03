"""Pluggable label sources: external, creatinine, external_override, consensus."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from src.preprocessing.inputsModel.clinical_labels import (
    ClinicalLabelConfig,
    derive_labels,
    select_operation_results,
)
from src.preprocessing.inputsModel.labels import parse_label
from src.preprocessing.operation_metadata import load_operation_windows


@dataclass(frozen=True)
class LabelSettings:
    source: str = 'external'  # external, creatinine, external_override, consensus
    csv_path: Path | None = None
    column: str = 'aki_label'
    kind: str = 'binary'
    clinical: ClinicalLabelConfig = field(default_factory=ClinicalLabelConfig)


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
    return {'stage': None, 'binary_label': None, 'status': 'unknown', 'reason': reason}


def _with_binary(result: dict) -> dict:
    stage = result.get('stage')
    binary = result.get('binary_label')
    if binary is None and stage is not None:
        binary = 1 if stage > 0 else -1
    return {**result, 'binary_label': binary}


def _read_external(extracted_dir: Path, patients: list[str], settings: LabelSettings):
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
    if mode not in {'last', 'each', 'combined'}:
        raise ValueError('Invalid postoperative_mode; choose last, each, or combined')
    operations = {
        key: _with_binary({**mapping[key], 'operation_id': key})
        for key in sorted(mapping)
    }
    stages = [row['stage'] for row in operations.values() if row['stage'] is not None]
    highest = max(stages, default=None)
    assessed = sum(
        row['stage'] is not None or row['binary_label'] is not None
        for row in operations.values()
    )
    metadata = {
        'operations': operations,
        'highest_observed_stage': highest,
        'operation_count': len(operations),
        'assessed_operations': assessed,
        'postoperative_mode': mode,
    }
    if not operations:
        chosen = _unknown('no_operations')
    elif mode == 'each':
        chosen = {
            'stage': None, 'binary_label': None, 'status': 'per_operation',
            'reason': 'operation_specific_results',
        }
    elif mode == 'last':
        chosen = operations[max(operations)]
    elif stages:
        # Ordinal severity and binary AKI coverage are assessed independently.
        selected = select_operation_results(operations, 'combined')
        chosen = {key: selected[key] for key in ('stage', 'status', 'reason')}
        binary_labels = [row['binary_label'] for row in operations.values()]
        if all(label is not None for label in binary_labels):
            chosen['binary_label'] = 1 if any(label == 1 for label in binary_labels) else -1
            if chosen['stage'] is None:
                chosen['status'] = 'determined'
                chosen['reason'] = 'combined_operation_binary_labels'
        else:
            chosen['binary_label'] = (
                None if chosen['stage'] is None else (1 if chosen['stage'] > 0 else -1)
            )
    elif all(row['binary_label'] is not None for row in operations.values()):
        binary = 1 if any(row['binary_label'] == 1 for row in operations.values()) else -1
        chosen = {
            'stage': None, 'binary_label': binary, 'status': 'determined',
            'reason': 'combined_operation_binary_labels',
        }
    else:
        chosen = _unknown('incomplete_operation_assessment')
    return {**chosen, **metadata}


def _merge_operation_sources(external: dict[int, dict], clinical: dict[int, dict], source: str):
    merged = {}
    for operation_id in sorted(set(external) | set(clinical)):
        ext = _with_binary(external.get(operation_id, _unknown('no_external_label')))
        auto = _with_binary(clinical.get(operation_id, _unknown('no_clinical_label')))
        if source == 'external_override':
            chosen = ext if ext['binary_label'] is not None else auto
        elif (ext['binary_label'] is not None and auto['binary_label'] is not None
              and ext['binary_label'] == auto['binary_label']):
            # A binary adjudication cannot manufacture an ordinal stage.
            chosen = {**(auto if ext['stage'] is None else ext),
                      'status': 'determined', 'reason': 'external_and_creatinine_agree'}
        else:
            chosen = _unknown('missing_or_discordant_labels')
        merged[operation_id] = {**chosen, 'operation_id': operation_id}
    return merged


def resolve_labels(extracted_dir: Path, patients: list[str], settings: LabelSettings):
    if settings.source not in {'external', 'creatinine', 'external_override', 'consensus'}:
        raise ValueError('labels.source must be external, creatinine, external_override, or consensus')
    external_patient, external_operations, operation_keyed, windows = {}, {}, False, {}
    if settings.source != 'creatinine':
        external_patient, external_operations, operation_keyed, windows = _read_external(
            Path(extracted_dir), patients, settings
        )
    if settings.clinical.postoperative_mode == 'each' and not operation_keyed and settings.source != 'creatinine':
        raise ValueError('Per-operation labels require an operation_id column in the external label CSV')

    clinical = derive_labels(extracted_dir, patients, settings.clinical) if settings.source != 'external' else {}
    results = {}
    evidence = _read_evidence(settings.csv_path, patients)
    for pid in patients:
        if settings.source == 'external' and operation_keyed:
            labels = external_operations.get(pid, {})
            operations = {
                window.operation_id: labels.get(window.operation_id, _unknown('no_external_label'))
                for window in windows[pid]
            }
            chosen = _select_operations(operations, settings.clinical.postoperative_mode)
        elif settings.source == 'external':
            chosen = external_patient.get(pid, _unknown('no_external_label'))
        elif settings.source == 'creatinine':
            chosen = _with_binary(clinical.get(pid, _unknown('no_clinical_label')))
        elif operation_keyed:
            clinical_result = clinical.get(pid, {})
            auto = clinical_result.get('operations', {})
            labels = external_operations.get(pid, {})
            valid_ids = {window.operation_id for window in windows[pid]}
            external_rows = {
                operation_id: labels.get(operation_id, _unknown('no_external_label'))
                for operation_id in valid_ids
            }
            chosen = _select_operations(
                _merge_operation_sources(external_rows, auto, settings.source),
                settings.clinical.postoperative_mode,
            )
        else:
            ext = external_patient.get(pid, _unknown('no_external_label'))
            auto = _with_binary(clinical.get(pid, _unknown('no_clinical_label')))
            if settings.source == 'external_override':
                chosen = ext if ext['binary_label'] is not None else auto
            elif (ext['binary_label'] is not None and auto['binary_label'] is not None
                  and ext['binary_label'] == auto['binary_label']):
                chosen = {**(auto if ext['stage'] is None else ext),
                          'status': 'determined', 'reason': 'external_and_creatinine_agree'}
            else:
                chosen = _unknown('missing_or_discordant_labels')
        results[pid] = {**_with_binary(chosen), 'aki_evidence': evidence[pid]}
    return results
