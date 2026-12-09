"""Independent recorded renal, mortality and favourable targets (paper eq. 4--9).

Recorded bits are distinct from signed training labels. Unknown is evidence
status, never a third class; none of these quantities is a probability.
"""
from __future__ import annotations

import csv
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from src.preprocessing.operation_metadata import OperationWindow

EVIDENCE_COLUMNS = (
    'patient_id', 'operation_id', 'termination', 'renal_followup_end_minutes',
    'renal_negative_adequate', 'renal_maximum_ascertained', 'verified_death_minutes',
    'survival_verified_through_minutes', 'provenance',
)


@dataclass(frozen=True)
class OutcomeConfig:
    """Optional reviewed evidence and a deliberately unset mortality horizon."""

    mortality_window_hours: float | None = None
    evidence_csv: Path | None = None

    def __post_init__(self) -> None:
        """Reject nonpositive or nonfinite explicitly configured mortality horizons."""
        horizon = self.mortality_window_hours
        if horizon is not None and (isinstance(horizon, bool) or not math.isfinite(horizon) or horizon <= 0):
            raise ValueError('mortality_window_hours must be positive and finite')


def _evidence_minutes(raw: str) -> float | None:
    """Parse optional finite common-clock minutes without sentinel coercion."""
    if not raw.strip():
        return None
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError('Evidence minutes must be finite')
    return value


def _evidence_flag(raw: str) -> bool | None:
    """Require literal true/false review flags; a blank means unknown."""
    if raw not in {'', 'true', 'false'}:
        raise ValueError('Evidence flags must be true, false, or blank')
    return None if raw == '' else raw == 'true'


def validate_episode_evidence(window: OperationWindow, evidence: EpisodeEvidence) -> None:
    """Reject reviewed claims that contradict the indexed operation boundaries."""
    death = evidence.verified_death_minutes
    if death is not None and window.start is not None and death < window.start:
        raise ValueError('Verified death precedes indexed operation')
    if evidence.termination == 'live' and death is not None and window.end is not None and death <= window.end:
        raise ValueError('Live termination contradicts verified intraoperative death')
    if evidence.termination == 'intraoperative_death':
        if death is not None and window.end is not None and death > window.end:
            raise ValueError('Intraoperative death cannot follow termination')
        if evidence.renal_negative_adequate is True or evidence.renal_maximum_ascertained is True:
            raise ValueError('Intraoperative death precludes postoperative renal assessment')
        terminal_time = death if death is not None else window.end
        survival = evidence.survival_verified_through_minutes
        if terminal_time is not None and survival is not None and survival >= terminal_time:
            raise ValueError('Survival contradicts intraoperative death')
    if evidence.renal_negative_adequate is True or evidence.renal_maximum_ascertained is True:
        followup = evidence.renal_followup_end_minutes
        if evidence.termination != 'live' or followup is None or (window.end is not None and followup < window.end):
            raise ValueError('Renal adequacy requires live completion and reliable postoperative follow-up')


def load_episode_evidence(
    path: Path | None, windows: Mapping[str, Sequence[OperationWindow]],
) -> dict[tuple[str, int], EpisodeEvidence]:
    """Load strict reviewed episode rows; do not fill absent rows with negatives."""
    if path is None:
        return {}
    evidence_path = Path(path)
    if not evidence_path.is_file():
        raise FileNotFoundError(f'Configured outcome evidence CSV not found: {evidence_path}')
    result = {}
    known = {(patient, window.operation_id): window
             for patient, episodes in windows.items() for window in episodes}
    with evidence_path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)) or set(headers) != set(EVIDENCE_COLUMNS):
            raise ValueError('Outcome evidence CSV requires the exact unique evidence schema')
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError('Invalid outcome evidence record shape')
            patient = row['patient_id'].strip()
            raw_id = row['operation_id'].strip()
            if not patient or re.fullmatch(r'[1-9][0-9]*', raw_id) is None:
                raise ValueError('Evidence requires patient_id and canonical operation_id')
            key = patient, int(raw_id)
            if key not in known:
                raise ValueError('Unknown patient/operation evidence key')
            if key in result:
                raise ValueError('Duplicate patient/operation evidence key')
            if not row['provenance'].strip():
                raise ValueError('Evidence row requires review provenance')
            evidence = EpisodeEvidence(
                termination=cast(
                    Literal['live', 'intraoperative_death', 'unknown'],
                    row['termination'].strip(),
                ),
                renal_followup_end_minutes=_evidence_minutes(row['renal_followup_end_minutes']),
                renal_negative_adequate=_evidence_flag(row['renal_negative_adequate'].strip()),
                renal_maximum_ascertained=_evidence_flag(row['renal_maximum_ascertained'].strip()),
                verified_death_minutes=_evidence_minutes(row['verified_death_minutes']),
                survival_verified_through_minutes=_evidence_minutes(row['survival_verified_through_minutes']),
                provenance=row['provenance'].strip(),
            )
            validate_episode_evidence(known[key], evidence)
            result[key] = evidence
    return result


@dataclass(frozen=True)
class EpisodeEvidence:
    """Reviewed evidence on the common minute clock; absence asserts nothing."""

    termination: Literal['live', 'intraoperative_death', 'unknown'] = 'unknown'
    renal_followup_end_minutes: float | None = None
    renal_negative_adequate: bool | None = None
    renal_maximum_ascertained: bool | None = None
    verified_death_minutes: float | None = None
    survival_verified_through_minutes: float | None = None
    provenance: str = ''

    def __post_init__(self) -> None:
        """Reject nonfinite measurements and unsupported or unreviewed claims."""
        if self.termination not in {'live', 'intraoperative_death', 'unknown'}:
            raise ValueError('Invalid termination; choose live, intraoperative_death, or unknown')
        times = (self.renal_followup_end_minutes, self.verified_death_minutes,
                 self.survival_verified_through_minutes)
        if any(value is not None and (isinstance(value, bool) or not math.isfinite(value))
               for value in times):
            raise ValueError('Evidence minutes must be finite')
        if (self.renal_followup_end_minutes is not None
                and self.verified_death_minutes is not None
                and self.renal_followup_end_minutes > self.verified_death_minutes):
            raise ValueError('Renal follow-up cannot extend beyond verified death')
        flags = (self.renal_negative_adequate, self.renal_maximum_ascertained)
        if any(flag is not None and type(flag) is not bool for flag in flags):
            raise ValueError('Renal adequacy and maximum ascertainment must be Boolean or unknown')
        if (self.verified_death_minutes is not None
                and self.survival_verified_through_minutes is not None
                and self.survival_verified_through_minutes >= self.verified_death_minutes):
            raise ValueError('Verified survival must precede verified death')
        if ((self.termination != 'unknown' or any(value is not None for value in (*times, *flags)))
                and not self.provenance.strip()):
            raise ValueError('Reviewed evidence requires provenance')


def assess_outcomes(
    window: OperationWindow, evidence: EpisodeEvidence, *,
    aki: int | None = None, stage: int | None = None,
    aki_reason: str = 'renal_evidence_insufficient',
    stage_reason: str = 'maximum_stage_unascertained',
    mortality_window_hours: float | None = None,
) -> RecordedOutcomes:
    """Apply independent mortality timing and the intraoperative-death exclusion.

    A caller supplies an already adjudicated renal target. The renal transition
    is deliberately not consulted for mortality, whose deadline is independent.
    """
    death = evidence.verified_death_minutes
    if evidence.termination == 'intraoperative_death':
        aki, stage = None, None
        aki_reason = stage_reason = 'intraoperative_death_nonassessable'
    mortality, reason = None, 'vital_followup_insufficient'
    if mortality_window_hours is None:
        reason = 'mortality_horizon_not_configured'
    elif not math.isfinite(mortality_window_hours) or mortality_window_hours <= 0:
        raise ValueError('mortality_window_hours must be positive and finite')
    elif evidence.termination == 'intraoperative_death':
        mortality, reason = 1, 'verified_intraoperative_death'
    elif window.start is None or window.end is None:
        reason = 'mortality_operation_boundary_missing'
    else:
        deadline = window.end + 60 * mortality_window_hours
        if not math.isfinite(deadline):
            raise ValueError('Mortality deadline must be finite')
        if death is not None and window.start <= death <= deadline:
            mortality, reason = 1, 'verified_death_in_window'
        elif (evidence.survival_verified_through_minutes is not None
                and evidence.survival_verified_through_minutes >= deadline):
            mortality, reason = 0, 'survival_verified_through_deadline'
    return RecordedOutcomes(aki, mortality, stage, aki_reason, stage_reason, reason)


def normalize_outcome(result: dict) -> dict:
    """Normalize every leaf, preserving signed external AKI and unknown severity."""
    stage = result.get('stage', result.get('aki_stage'))
    observed_stage = result.get('aki_observed_stage')
    if observed_stage is not None and (
        type(observed_stage) is not int or observed_stage not in {0, 1, 2, 3}
    ):
        raise ValueError('aki_observed_stage must be 0, 1, 2, 3, or unknown')
    binary = result.get('binary_label', result.get('aki_label'))
    if binary is not None and (type(binary) is not int or binary not in {-1, 1}):
        raise ValueError('Signed AKI label must be -1, +1, or unknown')
    aki = result.get('B_i', None if binary is None else int(binary == 1))
    if aki is None and stage is not None:
        aki = int(stage > 0)
    mortality = result.get('D_i')
    reason = result.get('aki_reason', result.get('reason', 'renal_evidence_insufficient'))
    recorded = RecordedOutcomes(
        aki, mortality, stage, reason,
        result.get('aki_stage_reason', reason if stage is not None else 'maximum_stage_unascertained'),
        result.get('mortality_reason', 'vital_followup_insufficient'),
    )
    return {**result, **recorded.as_dict()}


def select_recorded_outcomes(mapping: Mapping[int, dict], mode: str) -> dict:
    """Select final/each episodes or explicitly combine independent recorded targets."""
    if mode not in {'first', 'last', 'each', 'combined'}:
        raise ValueError('Invalid postoperative_mode; choose first, last, each, or combined')
    selection_policy = {
        'first': 'first indexed chronological operation',
        'last': 'last indexed operation',
        'each': 'per-operation outcomes',
        'combined': 'conservative all-operation combination',
    }[mode]
    operations = {key: normalize_outcome({**mapping[key], 'operation_id': key})
                  for key in sorted(mapping)}
    stages = [row['stage'] for row in operations.values() if row['stage'] is not None]
    observed = [row.get('highest_observed_stage') for row in operations.values()]
    highest = max((value for value in observed if value is not None), default=None)
    observed_stages = [row.get('aki_observed_stage') for row in operations.values()]
    if not operations:
        chosen = normalize_outcome({'reason': 'no_operations'})
    elif mode == 'first':
        if 1 not in operations:
            raise ValueError('postoperative_mode = first requires operation_id = 1')
        chosen = operations[1]
        return {**chosen, 'operations': operations,
                'highest_observed_stage': chosen.get('highest_observed_stage'),
                'all_operation_highest_observed_stage': highest,
                'selected_aki_observed_stage': chosen.get('aki_observed_stage'),
                'selected_for_analysis': True,
                'selected_outcome_availability': _outcome_availability(chosen),
                'selection_policy': selection_policy,
                'operation_count': len(operations),
                'assessed_operations': sum(row['B_i'] is not None for row in operations.values()),
                'postoperative_mode': mode, 'selected_operation_id': 1}
    elif mode == 'last':
        chosen = operations[max(operations)]
    elif mode == 'each':
        chosen = normalize_outcome({'reason': 'operation_specific_results'})
        chosen['status'] = 'per_operation'
    else:
        combined = {}
        for target in ('B_i', 'D_i'):
            bits = [row[target] for row in operations.values()]
            combined[target] = 1 if 1 in bits else (0 if all(value == 0 for value in bits) else None)
        stage = max(stages, default=None) if len(stages) == len(operations) or 3 in stages else None
        reason = ('combined_operation_stages' if stage is not None else
                  'incomplete_operation_assessment')
        aki_reason = ('combined_operation_binary_labels' if combined['B_i'] is not None else
                      'incomplete_operation_assessment')
        chosen = normalize_outcome({**combined, 'stage': stage, 'reason': reason,
                                    'aki_reason': aki_reason,
                                    'mortality_reason': 'combined_operation_mortality'})
        chosen['status'] = _status(stage)
    selected_observed_stage = (
        max((value for value in observed_stages if value is not None), default=None)
        if mode == 'combined' and (3 in observed_stages or all(value is not None for value in observed_stages))
        else chosen.get('aki_observed_stage') if mode in {'first', 'last'} else None
    )
    return {**chosen, 'operations': operations, 'highest_observed_stage': highest,
            'all_operation_highest_observed_stage': highest,
            'aki_observed_stage': selected_observed_stage,
            'selected_aki_observed_stage': selected_observed_stage,
            'selected_operation_id': max(operations) if mode == 'last' and operations else None,
            'selected_for_analysis': bool(operations),
            'selected_outcome_availability': _outcome_availability(chosen),
            'selection_policy': selection_policy,
            'operation_count': len(operations),
            'assessed_operations': sum(row['B_i'] is not None for row in operations.values()),
            'postoperative_mode': mode}


def _status(value: int | None) -> str:
    """Describe ascertainment without inventing a clinical outcome class."""
    return 'unknown' if value is None else 'determined'


def _outcome_availability(result: Mapping) -> str:
    """Report whether any selected model outcome is available, not its clinical meaning."""
    targets = ('B_i', 'D_i', 'G_i', 'aki_label', 'mortality_label', 'favourable_label',
               'stage', 'aki_stage', 'aki_observed_stage')
    return 'available' if any(result.get(target) is not None for target in targets) else 'unknown'


def _signed(value: int | None) -> int | None:
    """Adapt a recorded bit to the established minus/plus-one convention."""
    return None if value is None else 2 * value - 1


@dataclass(frozen=True)
class RecordedOutcomes:
    """Store independently ascertained bits and an optional maximum AKI stage."""

    B_i: int | None = None
    D_i: int | None = None
    aki_stage: int | None = None
    aki_reason: str = 'renal_evidence_insufficient'
    aki_stage_reason: str = 'maximum_stage_unascertained'
    mortality_reason: str = 'vital_followup_insufficient'

    def __post_init__(self) -> None:
        """Keep recorded bits, ordinal stages and signed labels unambiguous."""
        for name, value, domain in [('B_i', self.B_i, {0, 1}), ('D_i', self.D_i, {0, 1}),
                                    ('aki_stage', self.aki_stage, {0, 1, 2, 3})]:
            if value is not None and (type(value) is not int or value not in domain):
                raise ValueError(f'Invalid {name}')
        if self.aki_stage is not None and self.B_i != int(self.aki_stage > 0):
            raise ValueError('AKI stage contradicts recorded binary target')

    @property
    def G_i(self) -> int | None:
        """Apply equation (9), preserving one-sided adverse evidence."""
        if self.B_i == 1 or self.D_i == 1:
            return 0
        return 1 if self.B_i == self.D_i == 0 else None

    def as_dict(self) -> dict:
        """Expose recorded/signed targets and target-specific evidence diagnostics."""
        favourable_reason = (
            'adverse_outcome_established' if self.G_i == 0 else
            'survival_without_aki_established' if self.G_i == 1 else
            'renal_or_vital_evidence_insufficient'
        )
        return {
            'B_i': self.B_i, 'D_i': self.D_i, 'G_i': self.G_i,
            'aki_label': _signed(self.B_i),
            'mortality_label': _signed(self.D_i),
            'favourable_label': _signed(self.G_i),
            'aki_stage': self.aki_stage,
            'aki_status': _status(self.B_i), 'aki_reason': self.aki_reason,
            'aki_stage_status': _status(self.aki_stage),
            'aki_stage_reason': self.aki_stage_reason,
            'mortality_status': _status(self.D_i), 'mortality_reason': self.mortality_reason,
            'favourable_status': _status(self.G_i), 'favourable_reason': favourable_reason,
            'binary_label': _signed(self.B_i), 'stage': self.aki_stage,
            'status': _status(self.B_i), 'reason': self.aki_reason,
        }
