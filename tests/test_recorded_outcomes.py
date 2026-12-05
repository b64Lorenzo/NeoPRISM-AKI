"""Synthetic checks of paper Section 3.2, equations (4)--(9)."""

import pytest


@pytest.mark.parametrize('aki,death,favourable', [
    (0, 0, 1), (0, 1, 0), (0, None, None),
    (1, 0, 0), (1, 1, 0), (1, None, 0),
    (None, 0, None), (None, 1, 0), (None, None, None),
])
def test_favourability_uses_all_nine_independent_binary_combinations(aki, death, favourable):
    from src.preprocessing.inputsModel.outcomes import RecordedOutcomes

    result = RecordedOutcomes(B_i=aki, D_i=death)

    assert result.G_i == favourable
    exported = result.as_dict()
    for key, value in [('aki_label', aki), ('mortality_label', death),
                       ('favourable_label', favourable)]:
        assert exported[key] == (None if value is None else 2 * value - 1)
    assert exported['B_i'] == aki
    assert exported['D_i'] == death
    assert exported['G_i'] == favourable


@pytest.mark.parametrize('death,survival,expected', [
    (0, None, 1), (60, None, 1), (120, None, 1),
    (120.001, None, None), (None, 119.999, None), (None, 120, 0),
    (None, None, None), (121, 120, 0),
])
def test_mortality_has_its_own_inclusive_window(death, survival, expected):
    from src.preprocessing.inputsModel.outcomes import EpisodeEvidence, assess_outcomes
    from src.preprocessing.operation_metadata import OperationWindow

    evidence = EpisodeEvidence(verified_death_minutes=death,
                               survival_verified_through_minutes=survival,
                               provenance='synthetic reviewed record')
    result = assess_outcomes(OperationWindow(1, 0, 60, 90), evidence,
                             mortality_window_hours=1)

    assert result.D_i == expected
    assert result.B_i is None


@pytest.mark.parametrize('termination,aki,stage,expected_b,expected_stage', [
    ('intraoperative_death', 1, 2, None, None),
    ('live', 1, None, 1, None), ('live', 1, 2, 1, 2),
    ('live', None, None, None, None),
])
def test_death_does_not_replace_postoperative_renal_evidence(
        termination, aki, stage, expected_b, expected_stage):
    from src.preprocessing.inputsModel.outcomes import EpisodeEvidence, assess_outcomes
    from src.preprocessing.operation_metadata import OperationWindow

    death = 60 if termination == 'intraoperative_death' else 90
    evidence = EpisodeEvidence(termination=termination, verified_death_minutes=death,
                               provenance='synthetic review')
    result = assess_outcomes(OperationWindow(1, 0, 60, None), evidence,
                             aki=aki, stage=stage, mortality_window_hours=1)

    assert (result.B_i, result.aki_stage, result.D_i, result.G_i) == (
        expected_b, expected_stage, 1, 0)


def test_absent_mortality_horizon_does_not_default_to_72_hours():
    from src.preprocessing.inputsModel.outcomes import EpisodeEvidence, assess_outcomes
    from src.preprocessing.operation_metadata import OperationWindow

    result = assess_outcomes(OperationWindow(1, 0, 60, None),
                             EpisodeEvidence(termination='live',
                                             survival_verified_through_minutes=10000,
                                             provenance='review'))
    assert result.D_i is None
    assert result.mortality_reason == 'mortality_horizon_not_configured'


@pytest.mark.parametrize('kwargs', [
    {'verified_death_minutes': float('nan')},
    {'renal_followup_end_minutes': float('inf')},
    {'renal_negative_adequate': 1}, {'termination': 'survived'},
    {'verified_death_minutes': 90, 'survival_verified_through_minutes': 90},
    {'termination': 'live'},
])
def test_evidence_rejects_nonfinite_unreviewed_or_contradictory_claims(kwargs):
    from src.preprocessing.inputsModel.outcomes import EpisodeEvidence

    with pytest.raises(ValueError):
        EpisodeEvidence(**kwargs)


def test_renal_followup_cannot_extend_beyond_death_but_may_end_at_death():
    from src.preprocessing.inputsModel.outcomes import EpisodeEvidence

    with pytest.raises(ValueError, match='follow-up cannot extend beyond verified death'):
        EpisodeEvidence(termination='live', renal_followup_end_minutes=300,
                        verified_death_minutes=120, provenance='synthetic reviewed record')
    EpisodeEvidence(termination='live', renal_followup_end_minutes=120,
                    verified_death_minutes=120, provenance='synthetic reviewed record')


@pytest.mark.parametrize('kwargs', [
    {'B_i': -1}, {'D_i': True}, {'aki_stage': 4}, {'B_i': 0, 'aki_stage': 1},
])
def test_recorded_outcomes_validate_domains_and_consistency(kwargs):
    from src.preprocessing.inputsModel.outcomes import RecordedOutcomes

    with pytest.raises(ValueError):
        RecordedOutcomes(**kwargs)


@pytest.mark.parametrize('mode,expected', [('last', None), ('each', None), ('combined', 1)])
def test_every_leaf_has_independent_binary_target_before_selection(mode, expected):
    from src.preprocessing.inputsModel.clinical_labels import select_operation_results

    result = select_operation_results({
        1: {'stage': 1, 'status': 'determined', 'reason': 'adjudicated'},
        2: {'stage': None, 'status': 'unknown', 'reason': 'incomplete'},
    }, mode)
    assert result['B_i'] == expected
    assert result['operations'][1]['binary_label'] == 1
    assert result['operations'][1]['B_i'] == 1
    assert result['operations'][2]['B_i'] is None
    if mode == 'combined':
        assert result['stage'] is None
        assert result['aki_stage_status'] == 'unknown'
