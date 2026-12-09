"""Research-only operation-specific creatinine AKI outcome derivation.

Only serum-creatinine staging is automated here. Urine-output staging requires
validated interval coverage and is deliberately not inferred from spot readings.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace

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

    def validate(self, *, require_window: bool = True) -> None:
        """Require explicit mappings, and a window when the selected target needs one."""
        required = ('creatinine_parameter_id', 'creatinine_unit', 'baseline_strategy',
                    'threshold_profile')
        if require_window:
            required += ('window_hours',)
        for name in required:
            value = getattr(self, name)
            if value is None or (isinstance(value, str) and not value.strip()):
                raise ValueError(f'clinical_aki.{name} is required for clinical derivation')
        if self.postoperative_mode not in {'last', 'each', 'combined'}:
            raise ValueError('Invalid postoperative_mode; choose last, each, or combined')
        if self.baseline_strategy not in {'preoperative_last', 'preoperative_min', 'previous_lowest'}:
            raise ValueError('Invalid baseline_strategy')
        if self.threshold_profile not in {'neonatal_2017', 'kdigo_2012'}:
            raise ValueError('Invalid threshold_profile')
        window_hours = self.window_hours
        if window_hours is not None and (not math.isfinite(window_hours) or window_hours <= 0):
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


def _reference_readings(window, phases: dict, options: ClinicalLabelConfig) -> list:
    """Select only the indexed local preoperative reference, with legacy guards."""
    upper = window.start if window.start is not None else 0
    lower = getattr(window, 'preoperative_start', None)
    if lower is None and window.operation_id != 1:
        lower = upper
    pre = [(t, value) for t, value, operation_id in phases['preoperative']
           if t is not None and t < upper and (lower is None or t >= lower)
           and operation_id in (None, window.operation_id)]
    if options.include_intraoperative_baseline and window.start is not None and window.end is not None:
        pre += [(t, value) for t, value, operation_id in phases['intraoperative']
                if t is not None and window.start <= t < window.end
                and operation_id in (None, window.operation_id)]
    return sorted(pre)


def _observed_stage(pre: list, post: list, options: ClinicalLabelConfig) -> tuple[int, float | None]:
    """Apply creatinine triggers; absolute 0.3 rises use postoperative pairs only."""
    baseline = None
    if pre:
        baseline = (min(value for _, value in pre)
                    if options.baseline_strategy in {'preoperative_min', 'previous_lowest'}
                    else pre[-1][1])
    absolute_stage_three = 2.5 if options.threshold_profile == 'neonatal_2017' else 4.0
    stage = 0
    for timestamp, value in post:
        reference = baseline
        if options.baseline_strategy == 'previous_lowest':
            previous = [earlier for time, earlier in post if time < timestamp]
            candidates = ([baseline] if baseline is not None else []) + previous
            reference = min(candidates) if candidates else None
        if value >= absolute_stage_three or (reference is not None and value >= 3 * reference):
            stage = max(stage, 3)
        elif reference is not None and value >= 2 * reference:
            stage = max(stage, 2)
        elif reference is not None and value >= 1.5 * reference:
            stage = max(stage, 1)
        if any(0 < timestamp - time <= 2880 and value - earlier >= 0.3 - 1e-9
               for time, earlier in post if time < timestamp):
            stage = max(stage, 1)
    return stage, baseline


def _assess_operation(window: OperationWindow, phases: dict, options: ClinicalLabelConfig,
                      evidence, *, simple_binary: bool = False) -> dict:
    """Assess renal occurrence; binary mode can use available samples without review."""
    from src.preprocessing.inputsModel.outcomes import (
        normalize_outcome,
        validate_episode_evidence,
    )

    validate_episode_evidence(window, evidence)
    result = {'operation_id': window.operation_id, 'stage': None, 'binary_label': None,
              'provenance': window.provenance, 'postoperative_samples': 0,
              'highest_observed_stage': None}
    pre = _reference_readings(window, phases, options)
    if pre:
        result['baseline_mg_dl'] = (min(value for _, value in pre)
                                    if options.baseline_strategy in {'preoperative_min', 'previous_lowest'}
                                    else pre[-1][1])
    operation_end = window.end
    if operation_end is None:
        return normalize_outcome({**result, 'reason': 'operation_end_missing'})
    reason = None
    if evidence.termination == 'intraoperative_death':
        reason = 'intraoperative_death_nonassessable'
    elif not simple_binary and evidence.termination != 'live':
        reason = 'operation_termination_unknown'
    if reason is not None:
        return normalize_outcome({**result, 'reason': reason})
    window_hours = options.window_hours
    if window_hours is None and not simple_binary:
        raise ValueError('clinical_aki.window_hours is required for clinical derivation')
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
    if not simple_binary and evidence.verified_death_minutes is not None:
        censoring_caps.append(evidence.verified_death_minutes)
    if simple_binary:
        followup_complete = False
    else:
        if horizon is None:
            raise ValueError('clinical_aki.window_hours is required for strict clinical derivation')
        ascertainment_end = min([horizon, *censoring_caps])
        followup_complete = (
            evidence.renal_followup_end_minutes is not None
            and evidence.renal_followup_end_minutes >= ascertainment_end
        )
    post = sorted((t, value) for t, value, operation_id in phases['postoperative']
                  if t is not None and window.end <= t
                  and (horizon is None or t <= horizon)
                  and (evidence.renal_followup_end_minutes is None
                       or t <= evidence.renal_followup_end_minutes)
                  and all(t < cap for cap in observation_caps)
                  and operation_id in (None, window.operation_id))
    result['postoperative_samples'] = len(post)
    if window.start is None and window.provenance != 'legacy_summary':
        return normalize_outcome({**result, 'reason': 'operation_start_missing'})
    if not post:
        return normalize_outcome({**result, 'reason': 'no_postoperative_creatinine_in_window'})
    observed, _ = _observed_stage(pre, post, options)
    if simple_binary:
        binary = 1 if observed > 0 else (-1 if pre else None)
        reason = 'provisional_creatinine_only' if binary is not None else 'no_valid_preoperative_baseline'
        stage = observed if observed == 3 else None
        return normalize_outcome({
            **result,
            'stage': stage,
            'binary_label': binary,
            'highest_observed_stage': observed,
            'reason': reason,
            'aki_stage_reason': 'creatinine_only' if stage is not None else 'maximum_stage_unascertained',
        })
    negative_adequate = bool(pre) and evidence.renal_negative_adequate is True and followup_complete
    maximum_ascertained = bool(pre) and evidence.renal_maximum_ascertained is True and followup_complete
    binary = 1 if observed > 0 else (-1 if negative_adequate else None)
    stage = (observed if observed == 3 or (maximum_ascertained and binary is not None)
             else None)
    if binary is not None:
        reason = 'creatinine_only'
    elif not pre:
        reason = 'no_valid_preoperative_baseline'
    else:
        reason = 'renal_negative_evidence_inadequate'
    return normalize_outcome({**result, 'stage': stage, 'binary_label': binary,
                              'highest_observed_stage': observed,
                              'reason': reason,
                              'aki_stage_reason': 'creatinine_only' if stage is not None else 'maximum_stage_unascertained'})


def select_operation_results(mapping: Mapping[int, dict], mode: str) -> dict:
    """Select or explicitly combine normalized operations without changing inputs."""
    from src.preprocessing.inputsModel.outcomes import select_recorded_outcomes

    return select_recorded_outcomes(mapping, mode)


def derive_labels(extracted_dir, patient_ids: list[str], options: ClinicalLabelConfig,
                  evidence: Mapping | None = None, *, simple_binary: bool = False):
    """Assess renal windows strictly, or derive provisional binary creatinine labels.

    Strict mode requires reviewed ascertainment and a configured horizon. Simple
    binary mode can use available postoperative samples without either, but its
    negative label is provisional and does not imply complete follow-up.
    """
    from src.preprocessing.inputsModel.outcomes import EpisodeEvidence

    options.validate(require_window=not simple_binary)
    creatinine_parameter_id = options.creatinine_parameter_id
    creatinine_unit = options.creatinine_unit
    if creatinine_parameter_id is None or creatinine_unit is None:
        raise ValueError('Clinical derivation requires an explicit creatinine mapping and unit')
    evidence = evidence or {}
    catalog = {f'{phase}/{creatinine_parameter_id}': ParameterInfo(
        creatinine_parameter_id, phase, 'numeric', creatinine_unit, (), (), ())
        for phase in ('preoperative', 'intraoperative', 'postoperative')}
    rows, _ = load_observations(extracted_dir, catalog)
    grouped: dict[str, dict[str, list[tuple[float | None, float, int | None]]]] = defaultdict(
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
                (row.timestamp, _mg_dl(row.numeric_value, source_unit),
                 getattr(row, 'operation_id', None)))
    windows = load_operation_windows(extracted_dir, patient_ids)
    results = {}
    for patient in patient_ids:
        operations = {}
        for window in windows[patient]:
            phases = grouped.get(patient, defaultdict(list))
            episode_evidence = evidence.get((patient, window.operation_id), EpisodeEvidence())
            outcome = _assess_operation(
                window, phases, options, episode_evidence, simple_binary=simple_binary)
            if options.require_pre_post_creatinine:
                # Presence is not strict ascertainment or intraoperative substitution.
                available = outcome if simple_binary and not options.include_intraoperative_baseline else (
                    _assess_operation(window, phases, replace(options, include_intraoperative_baseline=False),
                                      episode_evidence, simple_binary=True))
                outcome['creatinine_pre_post_eligible'] = (
                    window.start is not None and available.get('baseline_mg_dl') is not None
                    and available['postoperative_samples'] > 0)
            operations[window.operation_id] = outcome
        results[patient] = select_operation_results(operations, options.postoperative_mode)
    return results
