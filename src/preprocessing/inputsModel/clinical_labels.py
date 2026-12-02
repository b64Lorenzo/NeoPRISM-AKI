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
    creatinine_parameter_id: str = 'kreatinine'
    creatinine_unit: str = 'umol/L'
    baseline_strategy: str = 'preoperative_last'  # preoperative_last, preoperative_min, previous_lowest
    window_hours: float = 72.0
    threshold_profile: str = 'neonatal_2017'  # neonatal_2017, kdigo_2012
    include_intraoperative_baseline: bool = False
    require_baseline: bool = True
    postoperative_mode: str = 'last'


def _mg_dl(value: float, unit: str) -> float:
    normalized = unit.lower().replace('µ', 'u').replace('μ', 'u').replace(' ', '')
    if normalized in ('umol/l', 'umol/liter', 'umol/litre'):
        return value / 88.4
    if normalized in ('mg/dl', 'mg/dl.'):
        return value
    raise ValueError(f'Unsupported creatinine unit: {unit!r}; choose umol/L or mg/dL')


def _assess_operation(window: OperationWindow, phases: dict, options: ClinicalLabelConfig) -> dict:
    result = {'operation_id': window.operation_id, 'stage': None, 'status': 'unknown',
              'provenance': window.provenance}
    pre = [(t, v) for t, v, _ in phases['preoperative'] if t is not None and t < 0]
    if (options.include_intraoperative_baseline
            and window.start is not None and window.end is not None):
        pre += [(t, v) for t, v, operation_id in phases['intraoperative']
                if t is not None and window.start <= t < window.end
                and operation_id in (None, window.operation_id)]
    pre.sort()
    baseline = None
    if pre:
        baseline = (min(v for _, v in pre)
                    if options.baseline_strategy in {'preoperative_min', 'previous_lowest'}
                    else pre[-1][1])
        result['baseline_mg_dl'] = baseline
    if window.end is None:
        return {**result, 'reason': 'operation_end_missing'}
    post = sorted((t, v) for t, v, operation_id in phases['postoperative']
                  if t is not None and window.end <= t <= window.end + 60 * options.window_hours
                  and (window.postoperative_end is None or t < window.postoperative_end)
                  and operation_id in (None, window.operation_id))
    result['postoperative_samples'] = len(post)
    if window.start is None and window.provenance != 'legacy_summary':
        return {**result, 'reason': 'operation_start_missing'}
    if not post:
        return {**result, 'reason': 'no_postoperative_creatinine_in_window'}
    if baseline is None:
        return {**result, 'reason': 'no_valid_preoperative_baseline'}
    stage = 0
    for t, value in post:
        ref = baseline
        if options.baseline_strategy == 'previous_lowest':
            earlier = [v for tm, v in post if tm < t]
            ref = min([baseline, *earlier])
        if value >= 3 * ref or value >= (2.5 if options.threshold_profile == 'neonatal_2017' else 4.0):
            stage = max(stage, 3)
        elif value >= 2 * ref:
            stage = max(stage, 2)
        elif value >= 1.5 * ref:
            stage = max(stage, 1)
        # Only timed pairs from this postoperative period establish a 48h rise.
        if any(0 < t - previous_t <= 2880 and value - previous_v >= 0.3 - 1e-9
               for previous_t, previous_v in post if previous_t < t):
            stage = max(stage, 1)
    return {**result, 'stage': stage, 'status': 'determined', 'reason': 'creatinine_only'}


def select_operation_results(mapping: Mapping[int, dict], mode: str) -> dict:
    """Select or conservatively combine already assessed operation outcomes.

    This is independent of creatinine derivation so episode-keyed external
    adjudications can use the same policy. Inputs are never modified.
    """
    if mode not in {'last', 'each', 'combined'}:
        raise ValueError('Invalid postoperative_mode; choose last, each, or combined')
    operations = {key: {**mapping[key], 'operation_id': key} for key in sorted(mapping)}
    stages = [result['stage'] for result in operations.values() if result['stage'] is not None]
    highest = max(stages, default=None)
    if not operations:
        chosen = {'stage': None, 'status': 'unknown', 'reason': 'no_operations'}
    elif mode == 'last':
        chosen = operations[max(operations)]
    elif mode == 'each':
        chosen = {'stage': None, 'status': 'per_operation', 'reason': 'operation_specific_results'}
    elif len(stages) == len(operations) or highest == 3:
        chosen = {'stage': highest, 'status': 'determined', 'reason': 'combined_operation_stages'}
    else:
        chosen = {'stage': None, 'status': 'unknown', 'reason': 'incomplete_operation_assessment'}
    return {**chosen, 'operations': operations, 'highest_observed_stage': highest,
            'operation_count': len(operations), 'assessed_operations': len(stages),
            'postoperative_mode': mode}


def derive_labels(extracted_dir, patient_ids: list[str], options: ClinicalLabelConfig):
    """Return patient-keyed selected outcomes and operation-keyed assessments.

    Timestamps and operation boundaries use minutes on the common first-operation
    clock. Each horizon starts at its own operation end; exported interval caps
    are exclusive. Stage 0 requires a baseline and postoperative evidence, and
    means no creatinine-defined AKI observed, not verified absence of AKI.
    """
    if options.postoperative_mode not in {'last', 'each', 'combined'}:
        raise ValueError('Invalid postoperative_mode; choose last, each, or combined')
    if options.baseline_strategy not in {'preoperative_last', 'preoperative_min', 'previous_lowest'}:
        raise ValueError('Invalid baseline_strategy')
    if options.threshold_profile not in {'neonatal_2017', 'kdigo_2012'}:
        raise ValueError('Invalid threshold_profile')
    if not math.isfinite(options.window_hours) or options.window_hours <= 0:
        raise ValueError('window_hours must be positive and finite')
    catalog = {f'{phase}/{options.creatinine_parameter_id}': ParameterInfo(
        options.creatinine_parameter_id, phase, 'numeric', options.creatinine_unit, (), (), ())
        for phase in ('preoperative', 'intraoperative', 'postoperative')}
    rows, _ = load_observations(extracted_dir, catalog)
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row.numeric_value is not None and row.numeric_value > 0:
            grouped[row.patient_id][row.phase].append(
                (row.timestamp, _mg_dl(row.numeric_value, options.creatinine_unit),
                 getattr(row, 'operation_id', None)))
    windows = load_operation_windows(extracted_dir, patient_ids)
    results = {}
    for pid in patient_ids:
        operations = {window.operation_id: _assess_operation(window, grouped[pid], options)
                      for window in windows[pid]}
        results[pid] = select_operation_results(operations, options.postoperative_mode)
    return results
