"""Synthetic renal ascertainment independent of mortality and maximum severity."""

import csv
from types import SimpleNamespace

import pytest

from src.preprocessing.inputsModel.clinical_labels import (
    ClinicalLabelConfig,
    derive_labels,
)
from src.preprocessing.inputsModel.outcomes import EpisodeEvidence

OPTIONS = ClinicalLabelConfig(
    'renal_marker', 'mg/dL', 'preoperative_last', 1, 'neonatal_2017', assessment='strict'
)


def write_case(root, pre=(-30, 1), post=((90, 2),), *, cap='', unit='mg/dL'):
    (root / 'operations.csv').write_text(
        'patient_id,operation_id,operation_start_minutes,operation_end_minutes,postoperative_end_minutes\n'
        f'p1,1,0,60,{cap}\n', encoding='utf8')
    for phase, values in [('preoperative', () if pre is None else (pre,)), ('postoperative', post)]:
        folder = root / phase
        folder.mkdir(exist_ok=True)
        with (folder / 'p1.csv').open('w', newline='', encoding='utf8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['time_minutes', 'parameter_id', 'value', 'unit', 'type', 'source_field'])
            writer.writerows([[t, 'renal_marker', value, unit, 'numeric', 'synthetic.marker']
                              for t, value in values])


def reviewed(**kwargs):
    return EpisodeEvidence(**{'termination': 'live', 'renal_followup_end_minutes': 120,
                              'provenance': 'synthetic reviewed coverage', **kwargs})


@pytest.mark.parametrize('value,negative,maximum,expected_b,expected_stage', [
    (1, None, None, None, None), (1, False, False, None, None),
    (1, True, True, 0, 0), (1, True, False, 0, None),
    (2, False, False, 1, None), (2, False, True, 1, 2),
    (3, False, False, 1, 3),
])
def test_renal_binary_and_maximum_coverage_are_separate(
        tmp_path, value, negative, maximum, expected_b, expected_stage):
    write_case(tmp_path, post=((90, value),))
    evidence = reviewed(renal_negative_adequate=negative, renal_maximum_ascertained=maximum)

    result = derive_labels(tmp_path, ['p1'], OPTIONS, {('p1', 1): evidence})['p1']

    assert (result['B_i'], result['stage']) == (expected_b, expected_stage)
    assert result['operations'][1]['binary_label'] == (None if expected_b is None else 2 * expected_b - 1)
    assert result['highest_observed_stage'] == {1: 0, 2: 2, 3: 3}[value]
    assert result['aki_stage_status'] == ('unknown' if expected_stage is None else 'determined')


def test_absent_reviewed_termination_does_not_infer_live_from_readings(tmp_path):
    write_case(tmp_path)
    result = derive_labels(tmp_path, ['p1'], OPTIONS)['p1']
    assert result['B_i'] is None
    assert result['stage'] is None
    assert result['reason'] == 'operation_termination_unknown'


def test_confirmed_aki_remains_positive_without_complete_renal_followup(tmp_path):
    write_case(tmp_path, post=((90, 2),))
    evidence = reviewed(renal_followup_end_minutes=None)

    result = derive_labels(tmp_path, ['p1'], OPTIONS, {('p1', 1): evidence})['p1']

    assert result['B_i'] == 1
    assert result['stage'] is None
    assert result['aki_status'] == 'determined'
    assert result['aki_stage_status'] == 'unknown'


def test_absolute_stage_three_trigger_is_assessable_without_preoperative_baseline(tmp_path):
    write_case(tmp_path, pre=None, post=((90, 2.5),))
    result = derive_labels(tmp_path, ['p1'], OPTIONS, {('p1', 1): reviewed()})['p1']

    assert result['B_i'] == 1
    assert result['stage'] == 3
    assert result['highest_observed_stage'] == 3
    assert 'baseline_mg_dl' not in result['operations'][1]


def test_mortality_horizon_is_not_shortened_by_renal_followup_or_horizon(tmp_path):
    from src.preprocessing.inputsModel.label_strategy import _record_operation
    from src.preprocessing.inputsModel.outcomes import OutcomeConfig
    from src.preprocessing.operation_metadata import load_operation_windows

    write_case(tmp_path, post=((130, 2),))
    evidence = reviewed(renal_followup_end_minutes=120, verified_death_minutes=200)
    renal = derive_labels(tmp_path, ['p1'], OPTIONS, {('p1', 1): evidence})['p1']
    window = load_operation_windows(tmp_path, ['p1'])['p1'][0]

    result = _record_operation(window, renal['operations'][1], evidence,
                               OutcomeConfig(mortality_window_hours=3))

    assert result['B_i'] is None
    assert result['D_i'] == 1
    assert result['G_i'] == 0
    assert result['mortality_reason'] == 'verified_death_in_window'


@pytest.mark.parametrize('post,pre', [((), (-30, 1)), (((90, 2),), None)])
def test_reviewed_coverage_does_not_invent_missing_creatinine(tmp_path, post, pre):
    write_case(tmp_path, post=post, pre=pre)
    evidence = reviewed(renal_negative_adequate=True, renal_maximum_ascertained=True)
    result = derive_labels(tmp_path, ['p1'], OPTIONS, {('p1', 1): evidence})['p1']
    assert result['B_i'] is None
    assert result['stage'] is None


@pytest.mark.parametrize('timestamp,cap,followup,death,eligible', [
    (60, '', 120, None, True), (120, '', 120, None, True),
    (120.001, '', 121, None, False), (99.999, 100, 120, None, True),
    (100, 100, 120, None, False), (90, '', 90, None, True),
    (90.001, '', 90, None, False),    (99.999, '', 100, 100, True),
    (100, '', 100, 100, False),
])
def test_renal_caps_are_independent_with_exclusive_death_and_transition(
        tmp_path, timestamp, cap, followup, death, eligible):
    write_case(tmp_path, post=((timestamp, 2),), cap=cap)
    evidence = reviewed(renal_followup_end_minutes=followup, verified_death_minutes=death)
    result = derive_labels(tmp_path, ['p1'], OPTIONS, {('p1', 1): evidence})['p1']
    assert result['B_i'] == (1 if eligible else None)
    assert result['operations'][1]['postoperative_samples'] == int(eligible)


def test_established_aki_survives_later_death_but_dead_samples_are_excluded(tmp_path):
    write_case(tmp_path, post=((90, 2), (100, 3), (110, 4)))
    evidence = reviewed(renal_followup_end_minutes=100, verified_death_minutes=100)
    result = derive_labels(tmp_path, ['p1'], OPTIONS, {('p1', 1): evidence})['p1']
    assert result['B_i'] == 1
    assert result['stage'] is None
    assert result['highest_observed_stage'] == 2
    assert result['operations'][1]['postoperative_samples'] == 1


def test_intraoperative_death_precludes_postoperative_renal_targets(tmp_path):
    write_case(tmp_path)
    evidence = EpisodeEvidence(termination='intraoperative_death', verified_death_minutes=60,
                               provenance='synthetic reviewed death')
    result = derive_labels(tmp_path, ['p1'], OPTIONS, {('p1', 1): evidence})['p1']
    assert result['B_i'] is None
    assert result['stage'] is None
    assert result['reason'] == 'intraoperative_death_nonassessable'


def test_selected_operation_uses_explicit_local_preoperative_interval(tmp_path, monkeypatch):
    from src.preprocessing.inputsModel import clinical_labels

    write_case(tmp_path, pre=(290, 1), post=((390, 2),))
    window = SimpleNamespace(operation_id=2, start=300, end=360, postoperative_end=500,
                             preoperative_start=250, postoperative_transition=500,
                             transition_status='explicit', provenance='operations')
    monkeypatch.setattr(clinical_labels, 'load_operation_windows', lambda *_: {'p1': (window,)})
    evidence = reviewed(renal_followup_end_minutes=420, renal_maximum_ascertained=True)
    result = derive_labels(tmp_path, ['p1'], OPTIONS, {('p1', 2): evidence})['p1']
    assert result['B_i'] == 1
    assert result['stage'] == 2
    assert result['baseline_mg_dl'] == 1
    assert result['operations'][2]['operation_id'] == 2


@pytest.mark.parametrize('post,expected_b,expected_stage,expected_observed_stage', [
    (((90, 1.3),), None, None, 0),
    (((90, 1.0), (110, 1.3)), 1, 1, 1),
])
def test_absolute_rise_requires_a_postoperative_pair(
        tmp_path, post, expected_b, expected_stage, expected_observed_stage):
    write_case(tmp_path, pre=(-30, 1), post=post)
    evidence = reviewed(renal_maximum_ascertained=True)
    result = derive_labels(tmp_path, ['p1'], OPTIONS, {('p1', 1): evidence})['p1']
    assert result['B_i'] == expected_b
    assert result['stage'] == expected_stage
    assert result['highest_observed_stage'] == expected_observed_stage


def test_direct_clinical_derivation_requires_explicit_protocol_before_io(tmp_path):
    with pytest.raises(ValueError, match='creatinine_parameter_id'):
        derive_labels(tmp_path, ['p1'], ClinicalLabelConfig())


@pytest.mark.parametrize('value,expected_b', [(1, None), (2, 1)])
def test_renal_negative_and_submaximal_stage_require_complete_horizon_followup(
        tmp_path, value, expected_b):
    write_case(tmp_path, post=((90, value),))
    evidence = reviewed(renal_followup_end_minutes=100,
                        renal_negative_adequate=True,
                        renal_maximum_ascertained=True)

    result = derive_labels(tmp_path, ['p1'], OPTIONS, {('p1', 1): evidence})['p1']

    assert result['B_i'] == expected_b
    assert result['stage'] is None


def test_renal_negative_requires_followup_through_the_configured_horizon(tmp_path):
    write_case(tmp_path, post=((90, 1),))
    evidence = reviewed(renal_followup_end_minutes=100,
                        renal_negative_adequate=True,
                        renal_maximum_ascertained=True)

    result = derive_labels(tmp_path, ['p1'], OPTIONS, {('p1', 1): evidence})['p1']

    assert result['B_i'] is None
    assert result['stage'] is None
    assert result['reason'] == 'renal_negative_evidence_inadequate'


def test_renal_negative_followup_through_an_earlier_exclusive_cap_is_adequate(tmp_path):
    write_case(tmp_path, post=((90, 1),), cap='100')
    evidence = reviewed(renal_followup_end_minutes=100,
                        renal_negative_adequate=True,
                        renal_maximum_ascertained=True)

    result = derive_labels(tmp_path, ['p1'], OPTIONS, {('p1', 1): evidence})['p1']

    assert result['B_i'] == 0
    assert result['stage'] == 0


def test_extracted_creatinine_unit_must_match_configured_unit(tmp_path):
    write_case(tmp_path, pre=(-30, 88.4), post=((90, 176.8),), unit='umol/L')
    evidence = reviewed(renal_negative_adequate=False, renal_maximum_ascertained=False)

    with pytest.raises(ValueError, match='unit'):
        derive_labels(tmp_path, ['p1'], OPTIONS, {('p1', 1): evidence})
