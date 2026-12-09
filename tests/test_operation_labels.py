import csv

import pytest

from src.preprocessing.inputsModel.clinical_labels import (
    ClinicalLabelConfig,
    derive_labels,
)

OPERATION_COLUMNS = [
    'patient_id', 'operation_id', 'operation_start_minutes',
    'operation_end_minutes', 'postoperative_end_minutes',
]


def write_operations(root, rows, columns=OPERATION_COLUMNS):
    with (root / 'operations.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows([['p1', *row] for row in rows])


def write_readings(root, phase, readings):
    folder = root / phase
    folder.mkdir(exist_ok=True)
    with (folder / 'p1.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time_minutes', 'parameter_id', 'value', 'unit', 'type', 'source_field'])
        writer.writerows([[t, 'kreatinine', value, 'mg/dL', 'numeric', 'synthetic.creatinine']
                          for t, value in readings])


def derive(root, **kwargs):
    from src.preprocessing.inputsModel.outcomes import EpisodeEvidence
    from src.preprocessing.operation_metadata import load_operation_windows

    protocol = {
        'creatinine_parameter_id': 'kreatinine',
        'creatinine_unit': 'mg/dL',
        'baseline_strategy': 'preoperative_last',
        'window_hours': 72,
        'threshold_profile': 'neonatal_2017',
        'assessment': 'strict',
    }
    protocol.update(kwargs)
    options = ClinicalLabelConfig(**protocol)
    options.validate()
    windows = load_operation_windows(root, ['p1'])
    evidence = {}
    for window in windows['p1']:
        if window.end is None:
            evidence[('p1', window.operation_id)] = EpisodeEvidence()
            continue
        window_hours = options.window_hours
        if window_hours is None:
            raise AssertionError('The explicit synthetic clinical protocol must include a horizon')
        followup_end = window.postoperative_end
        if followup_end is None:
            followup_end = window.end + 60 * window_hours
        if followup_end >= window.end:
            evidence[('p1', window.operation_id)] = EpisodeEvidence(
                termination='live', renal_followup_end_minutes=followup_end,
                renal_negative_adequate=True, renal_maximum_ascertained=True,
                provenance='synthetic reviewed follow-up',
            )
        else:
            evidence[('p1', window.operation_id)] = EpisodeEvidence(
                termination='live', provenance='synthetic operation completion',
            )
    return derive_labels(root, ['p1'], options, evidence)['p1']


def test_observation_loader_preserves_optional_operation_ids(tmp_path):
    from src.preprocessing.plotting.data import load_observations
    from src.preprocessing.plotting.selection import ParameterInfo

    folder = tmp_path / 'postoperative'
    folder.mkdir()
    with (folder / 'p1.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time_minutes', 'parameter_id', 'value', 'unit', 'type', 'source_field', 'operation_id'])
        writer.writerow([90, 'kreatinine', 2, 'mg/dL', 'numeric', 'synthetic', 1])
        writer.writerow([390, 'kreatinine', 1, 'mg/dL', 'numeric', 'synthetic', 2])
    catalog = {
        'postoperative/kreatinine': ParameterInfo(
            'kreatinine', 'postoperative', 'numeric', 'mg/dL', (), (), ()
        )
    }

    observations, patients = load_observations(tmp_path, catalog)

    assert patients == ['p1']
    assert [row.operation_id for row in observations] == [1, 2]


def test_default_last_uses_final_operation_without_losing_earlier_result(tmp_path):
    write_operations(tmp_path, [[2, 300, 360, 500], [1, 0, 60, '']])
    (tmp_path / 'summary.csv').write_text('patient_id,operation_end_minutes\np1,60\n')
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(390, 1), (90, 2)])

    result = derive(tmp_path)

    assert result['stage'] is None
    assert result['status'] == 'unknown'
    assert result['postoperative_mode'] == 'last'
    assert result['operation_count'] == 2
    assert result['assessed_operations'] == 1
    assert result['highest_observed_stage'] == 2
    assert list(result['operations']) == [1, 2]
    first, final = result['operations'][1], result['operations'][2]
    assert first['operation_id'] == 1
    assert first['stage'] is None
    assert first['B_i'] == 1
    assert first['reason'] == 'creatinine_only'
    assert first['baseline_mg_dl'] == 1
    assert first['postoperative_samples'] == 1
    assert final['operation_id'] == 2
    assert final['stage'] is None
    assert final['B_i'] is None
    assert final['reason'] == 'no_valid_preoperative_baseline'
    assert 'baseline_mg_dl' not in final
    assert final['postoperative_samples'] == 1



def test_observed_stage_aggregation_keeps_selected_and_combined_semantics():
    from src.preprocessing.inputsModel.outcomes import select_recorded_outcomes

    operations = {
        1: {'stage': 0, 'aki_observed_stage': 0, 'highest_observed_stage': 0},
        2: {'stage': 3, 'aki_observed_stage': 3, 'highest_observed_stage': 3},
        3: {'stage': 1, 'aki_observed_stage': 1, 'highest_observed_stage': 1},
    }

    assert select_recorded_outcomes(operations, 'first')['aki_observed_stage'] == 0
    assert select_recorded_outcomes(operations, 'last')['aki_observed_stage'] == 1
    assert select_recorded_outcomes(operations, 'combined')['aki_observed_stage'] == 3
    assert select_recorded_outcomes(operations, 'first')['selected_operation_id'] == 1
    assert select_recorded_outcomes(operations, 'last')['selected_operation_id'] == 3
    assert select_recorded_outcomes(operations, 'combined')['selected_operation_id'] is None
    assert select_recorded_outcomes(operations, 'first')['selected_aki_observed_stage'] == 0
    assert select_recorded_outcomes(operations, 'combined')['all_operation_highest_observed_stage'] == 3


def test_combined_observed_stage_does_not_turn_unknown_into_zero():
    from src.preprocessing.inputsModel.outcomes import select_recorded_outcomes

    operations = {
        1: {'stage': None, 'aki_observed_stage': None},
        2: {'stage': 0, 'aki_observed_stage': 0},
    }

    assert select_recorded_outcomes(operations, 'combined')['aki_observed_stage'] is None

@pytest.mark.parametrize(
    'first, later, expected_stage, expected_observed',
    [
        ({'stage': 0, 'binary_label': -1, 'highest_observed_stage': 0},
         {'stage': 3, 'binary_label': 1, 'highest_observed_stage': 3}, 0, 0),
        ({'stage': None, 'binary_label': None, 'highest_observed_stage': None},
         {'stage': 3, 'binary_label': 1, 'highest_observed_stage': 3}, None, None),
    ],
)
def test_first_selects_operation_one_without_later_stage_fallback(
    first, later, expected_stage, expected_observed
):
    from src.preprocessing.inputsModel.clinical_labels import select_operation_results

    result = select_operation_results({2: later, 1: first}, 'first')

    assert result['stage'] == expected_stage
    assert result['B_i'] == (None if expected_stage is None else int(expected_stage > 0))
    assert result['selected_operation_id'] == 1
    assert result['highest_observed_stage'] == expected_observed
    assert result['all_operation_highest_observed_stage'] == 3
    assert result['selected_aki_observed_stage'] is None
    assert result['selected_for_analysis'] is True
    assert result['selection_policy'] == 'first indexed chronological operation'
    assert result['selected_outcome_availability'] == (
        'available' if expected_stage is not None else 'unknown'
    )
    assert list(result['operations']) == [1, 2]


@pytest.mark.parametrize('mode, expected_stage, expected_status', [
    ('last', 0, 'determined'),
    ('each', None, 'per_operation'),
    ('combined', 2, 'determined'),
])
def test_selection_helper_is_pure_and_preserves_every_operation(mode, expected_stage, expected_status):
    from src.preprocessing.inputsModel.clinical_labels import select_operation_results
    operations = {
        2: {'stage': 0, 'status': 'determined', 'reason': 'external_adjudicated',
            'highest_observed_stage': 0},
        1: {'stage': 2, 'status': 'determined', 'reason': 'external_adjudicated',
            'highest_observed_stage': 2},
    }
    original = {key: dict(value) for key, value in operations.items()}

    result = select_operation_results(operations, mode)

    assert operations == original
    assert result['stage'] == expected_stage
    assert result['status'] == expected_status
    assert result['highest_observed_stage'] == 2
    assert result['operation_count'] == 2
    assert result['assessed_operations'] == 2
    assert result['postoperative_mode'] == mode
    assert list(result['operations']) == [1, 2]
    assert result['operations'][2]['operation_id'] == 2
    if mode == 'each':
        assert result['reason'] == 'operation_specific_results'
    result['operations'][1]['stage'] = 0
    assert operations == original


@pytest.mark.parametrize('known_stage, expected', [(0, None), (1, None), (2, None), (3, 3)])
def test_combined_missing_window_is_unknown_except_established_stage3(known_stage, expected):
    from src.preprocessing.inputsModel.clinical_labels import select_operation_results
    result = select_operation_results({
        1: {'stage': known_stage, 'status': 'determined', 'reason': 'creatinine_only',
            'highest_observed_stage': known_stage},
        2: {'stage': None, 'status': 'unknown', 'reason': 'operation_end_missing'},
    }, 'combined')
    assert result['stage'] == expected
    assert result['status'] == ('unknown' if expected is None else 'determined')
    assert result['highest_observed_stage'] == known_stage
    assert result['assessed_operations'] == 1
    assert result['operations'][2]['stage'] is None


def test_external_clinical_stage_does_not_fill_raw_observed_stage_diagnostic():
    from src.preprocessing.inputsModel.outcomes import select_recorded_outcomes

    result = select_recorded_outcomes({
        1: {'stage': 3, 'aki_stage': 3, 'aki_observed_stage': None},
    }, 'first')

    assert result['stage'] == 3
    assert result['aki_stage'] == 3
    assert result['highest_observed_stage'] is None
    assert result['all_operation_highest_observed_stage'] is None
    assert result['selected_aki_observed_stage'] is None


@pytest.mark.parametrize('mode', ['last', 'each', 'combined'])
def test_empty_selection_remains_unknown(mode):
    from src.preprocessing.inputsModel.clinical_labels import select_operation_results
    result = select_operation_results({}, mode)
    assert result['stage'] is None
    assert result['status'] == 'unknown'
    assert result['operations'] == {}
    assert result['highest_observed_stage'] is None
    assert result['operation_count'] == result['assessed_operations'] == 0


@pytest.mark.parametrize('mode, expected_stage', [('each', None), ('combined', None)])
def test_derivation_reuses_operation_selection_modes(tmp_path, mode, expected_stage):
    write_operations(tmp_path, [[1, 0, 60, ''], [2, 300, 360, 500]])
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(90, 2), (390, 1)])
    result = derive(tmp_path, postoperative_mode=mode)
    assert result['stage'] == expected_stage
    assert result['operations'][1]['stage'] is None
    assert result['operations'][1]['B_i'] == 1
    assert result['operations'][2]['stage'] is None
    assert result['operations'][2]['B_i'] is None
    assert result['operations'][2]['reason'] == 'no_valid_preoperative_baseline'
    if mode == 'each':
        assert result['status'] == 'per_operation'
        assert result['reason'] == 'operation_specific_results'
    else:
        assert result['status'] == 'unknown'
        assert result['B_i'] == 1
        assert result['aki_status'] == 'determined'
        assert result['aki_stage_status'] == 'unknown'
        assert result['G_i'] == 0


def test_invalid_postoperative_mode_is_rejected_before_assessment(tmp_path):
    from src.preprocessing.inputsModel.clinical_labels import select_operation_results
    with pytest.raises(ValueError, match='postoperative_mode'):
        select_operation_results({}, 'pooled')
    with pytest.raises(ValueError, match='postoperative_mode'):
        derive(tmp_path, postoperative_mode='pooled')


@pytest.mark.parametrize('strategy', ['preoperative_last', 'preoperative_min', 'previous_lowest'])
def test_baseline_never_relabels_interoperation_history_as_preoperative(tmp_path, strategy):
    write_operations(tmp_path, [[1, 0, 60, ''], [2, 300, 360, 500]])
    write_readings(tmp_path, 'preoperative', [(-60, 1), (0, 0.1), (200, 0.2)])
    write_readings(tmp_path, 'postoperative', [(90, 1), (390, 1)])
    result = derive(tmp_path, baseline_strategy=strategy)
    first, second = result['operations'].values()
    assert first['baseline_mg_dl'] == 1
    assert 'baseline_mg_dl' not in second
    assert [first['stage'], second['stage']] == [None, None]
    assert second['B_i'] is None
    assert second['reason'] == 'no_valid_preoperative_baseline'


def test_unverified_prior_cap_does_not_seed_next_operation_baseline(tmp_path):
    write_operations(tmp_path, [[1, 0, 60, 200], [2, 300, 360, 500]])
    write_readings(tmp_path, 'preoperative', [(-60, 1), (250, 0.1)])
    write_readings(tmp_path, 'postoperative', [(90, 1), (390, 1.5)])

    result = derive(tmp_path)

    second = result['operations'][2]
    assert 'baseline_mg_dl' not in second
    assert second['B_i'] is None
    assert second['reason'] == 'no_valid_preoperative_baseline'


def test_intraoperative_baseline_is_opt_in_and_local_to_selected_half_open_operation(tmp_path):
    write_operations(tmp_path, [[1, 0, 60, ''], [2, 300, 360, 500]])
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'intraoperative', [
        (-1, 0.05), (0, 0.8), (59, 0.8), (60, 0.1),
        (200, 0.1), (300, 0.2), (359, 0.2), (360, 0.1),
    ])
    write_readings(tmp_path, 'postoperative', [(90, 0.8), (390, 0.4)])

    default = derive(tmp_path)
    included = derive(tmp_path, include_intraoperative_baseline=True)

    default_first, default_second = default['operations'].values()
    assert default_first['baseline_mg_dl'] == 1
    assert 'baseline_mg_dl' not in default_second
    assert [default_first['stage'], default_second['stage']] == [None, None]
    assert [episode['baseline_mg_dl'] for episode in included['operations'].values()] == [0.8, 0.2]
    assert [episode['stage'] for episode in included['operations'].values()] == [None, 2]


def test_end_only_legacy_metadata_cannot_invent_an_intraoperative_start(tmp_path):
    (tmp_path / 'summary.csv').write_text('patient_id,operation_end_minutes\np1,60\n')
    write_readings(tmp_path, 'intraoperative', [(30, 0.8)])
    write_readings(tmp_path, 'postoperative', [(90, 1)])
    result = derive(tmp_path, include_intraoperative_baseline=True)
    assert result['stage'] is None
    assert result['reason'] == 'no_valid_preoperative_baseline'


def test_indexed_operation_with_unknown_start_is_not_assessable(tmp_path):
    write_operations(tmp_path, [[2, '', 360, 500]])
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(390, 2)])
    result = derive(tmp_path)
    assert result['stage'] is None
    assert result['reason'] == 'operation_start_missing'
    assert result['operations'][2]['stage'] is None
    assert result['postoperative_samples'] == 1


def test_incomplete_last_operation_does_not_fall_back_even_when_earlier_stage3(tmp_path):
    write_operations(tmp_path, [[1, 0, 60, ''], [2, 300, '', '']])
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(90, 3)])
    result = derive(tmp_path)
    assert result['stage'] is None
    assert result['reason'] == 'operation_end_missing'
    assert result['operation_id'] == 2
    assert result['highest_observed_stage'] == 3
    assert result['assessed_operations'] == 1


def test_optional_observation_operation_id_must_match_local_window(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from src.preprocessing.inputsModel import clinical_labels
    write_operations(tmp_path, [[1, 0, 60, ''], [2, 300, 360, 500]])
    readings = [
        ('preoperative', -60, 1, None),
        ('intraoperative', 30, 0.2, 2),
        ('intraoperative', 330, 0.2, 1),
        ('postoperative', 90, 3, 2),
        ('postoperative', 100, 1, 1),
        ('postoperative', 390, 3, 1),
        ('postoperative', 400, 1, 2),
        ('postoperative', 500, 3, 2),
    ]
    rows = [SimpleNamespace(patient_id='p1', phase=phase, timestamp=t, numeric_value=value,
                            unit='mg/dL',
                            operation_id=operation_id)
            for phase, t, value, operation_id in readings]
    monkeypatch.setattr(clinical_labels, 'load_observations', lambda *_: (rows, ['p1']))

    result = derive(tmp_path, include_intraoperative_baseline=True)

    assert [episode['stage'] for episode in result['operations'].values()] == [None, None]
    assert [episode['postoperative_samples'] for episode in result['operations'].values()] == [1, 1]
    first, second = result['operations'].values()
    assert first['baseline_mg_dl'] == 1
    assert 'baseline_mg_dl' not in second
    assert second['reason'] == 'no_valid_preoperative_baseline'


@pytest.mark.parametrize('strategy', ['preoperative_last', 'previous_lowest'])
def test_cross_window_point6_to_point95_does_not_create_stage1(tmp_path, strategy):
    write_operations(tmp_path, [[1, 0, 60, ''], [2, 300, 360, 500]])
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(90, 0.6), (390, 0.95)])
    result = derive(tmp_path, baseline_strategy=strategy, postoperative_mode='combined')
    assert result['stage'] is None
    assert result['status'] == 'unknown'
    assert [episode['stage'] for episode in result['operations'].values()] == [None, None]
    assert result['highest_observed_stage'] == 0


@pytest.mark.parametrize('timestamp, cap, expected', [
    (59.999, '', None), (60, '', 0), (120, '', 0), (120.001, '', None),
    (99.999, 100, 0), (100, 100, None), (120, 120, None),
])
def test_operation_end_and_horizon_are_inclusive_but_window_cap_is_exclusive(
        tmp_path, timestamp, cap, expected):
    write_operations(tmp_path, [[1, 0, 60, cap]])
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(timestamp, 1)])
    result = derive(tmp_path, window_hours=1)
    assert result['stage'] == expected
    assert result['postoperative_samples'] == (0 if expected is None else 1)


def test_next_operation_start_excludes_postoperative_measurement_even_with_blank_cap(tmp_path):
    write_operations(tmp_path, [[1, 0, 60, ''], [2, 120, 180, '']])
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(120, 3)])
    result = derive(tmp_path, postoperative_mode='combined', window_hours=1)
    assert [episode['postoperative_samples'] for episode in result['operations'].values()] == [0, 0]
    assert result['stage'] is None
    assert result['highest_observed_stage'] is None


def test_inferred_next_operation_start_does_not_complete_negative_followup(tmp_path):
    write_operations(tmp_path, [[1, 0, 60, ''], [2, 120, 180, '']])
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(90, 1)])

    result = derive(tmp_path, postoperative_mode='combined')
    first = result['operations'][1]

    assert first['B_i'] is None
    assert first['aki_stage'] is None
    assert first['aki_reason'] == 'renal_negative_evidence_inadequate'


def test_explicit_transition_can_complete_negative_followup(tmp_path):
    columns = [
        'patient_id', 'operation_id', 'operation_start_minutes',
        'operation_end_minutes', 'postoperative_end_minutes',
        'postoperative_transition_minutes', 'transition_status',
    ]
    write_operations(tmp_path, [
        [1, 0, 60, 120, 120, 'explicit'],
        [2, 120, 180, '', '', 'unverified'],
    ], columns=columns)
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(90, 1)])

    first = derive(tmp_path)['operations'][1]

    assert first['B_i'] == 0
    assert first['aki_stage'] == 0
    assert first['aki_stage_status'] == 'determined'


@pytest.mark.parametrize('early_value, expected_stage, expected_assessed', [
    (1, None, 0), (2, None, 1), (3, 3, 1),
])
def test_combined_derivation_keeps_missing_period_unknown_with_stage3_ceiling(
        tmp_path, early_value, expected_stage, expected_assessed):
    write_operations(tmp_path, [[1, 0, 60, ''], [2, 300, 360, 500]])
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(90, early_value)])
    result = derive(tmp_path, postoperative_mode='combined')
    assert result['stage'] == expected_stage
    assert result['highest_observed_stage'] == {1: 0, 2: 2, 3: 3}[early_value]
    assert result['assessed_operations'] == expected_assessed
    assert result['operations'][2]['stage'] is None
    assert result['operations'][2]['reason'] == 'no_postoperative_creatinine_in_window'


@pytest.mark.parametrize('difference, expected', [(2880, 1), (2880.001, 0)])
def test_48_hour_rise_uses_timed_pairs_inside_one_window(tmp_path, difference, expected):
    write_operations(tmp_path, [[1, 0, 60, '']])
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(60, 0.6), (60 + difference, 0.95)])
    assert derive(tmp_path)['stage'] == expected


def test_previous_lowest_still_compares_earlier_values_within_selected_window(tmp_path):
    write_operations(tmp_path, [[1, 0, 60, '']])
    write_readings(tmp_path, 'preoperative', [(-60, 2)])
    write_readings(tmp_path, 'postoperative', [(60, 0.5), (300, 1.5)])
    assert derive(tmp_path, baseline_strategy='previous_lowest')['stage'] == 3


def test_previous_lowest_does_not_cross_windows_even_beyond_48_hours(tmp_path):
    write_operations(tmp_path, [[1, 0, 60, ''], [2, 3500, 3560, 4000]])
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(90, 0.4), (3590, 0.95)])
    result = derive(tmp_path, baseline_strategy='previous_lowest', postoperative_mode='combined')
    assert result['stage'] is None
    assert result['status'] == 'unknown'
    assert [episode['stage'] for episode in result['operations'].values()] == [None, None]


def test_each_operation_horizon_is_relative_to_its_own_end(tmp_path):
    write_operations(tmp_path, [[1, 0, 60, ''], [2, 300, 360, 500]])
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(60, 1), (361, 1), (420, 2), (420.001, 3)])
    result = derive(tmp_path, window_hours=1)
    assert result['stage'] is None
    assert result['operations'][1]['stage'] == 0
    assert result['operations'][2]['stage'] is None
    assert result['operations'][2]['binary_label'] == 1
    assert result['operations'][2]['reason'] == 'creatinine_only'
    assert 'baseline_mg_dl' not in result['operations'][2]
    assert [episode['postoperative_samples'] for episode in result['operations'].values()] == [1, 2]


def test_selected_second_operation_without_local_reference_remains_unknown(tmp_path):
    write_operations(tmp_path, [[2, 300, 360, 500]])
    (tmp_path / 'summary.csv').write_text(
        'patient_id,operation_count,original_operation_count,selected_operation_id\np1,1,2,2\n')
    write_readings(tmp_path, 'preoperative', [(-60, 1), (290, 0.1)])
    write_readings(tmp_path, 'postoperative', [(90, 3), (390, 1)])
    result = derive(tmp_path)
    assert result['stage'] is None
    assert result['status'] == 'unknown'
    assert list(result['operations']) == [2]
    assert result['operation_count'] == 1
    assert result['operation_id'] == 2
    assert result['reason'] == 'no_valid_preoperative_baseline'
    assert 'baseline_mg_dl' not in result
    assert result['postoperative_samples'] == 1


@pytest.mark.parametrize('mode', ['last', 'each', 'combined'])
def test_derivation_is_invariant_to_metadata_and_reading_row_order(tmp_path, mode):
    operations = [[1, 0, 60, ''], [2, 300, 360, 500], [3, 600, 660, 800]]
    pre = [(-120, 0.8), (-60, 1)]
    post = [(60, 2), (90, 1.8), (360, 1), (390, 1), (660, 3), (700, 2.8)]
    write_operations(tmp_path, operations)
    write_readings(tmp_path, 'preoperative', pre)
    write_readings(tmp_path, 'postoperative', post)
    expected = derive(tmp_path, postoperative_mode=mode)
    write_operations(tmp_path, list(reversed(operations)))
    write_readings(tmp_path, 'preoperative', list(reversed(pre)))
    write_readings(tmp_path, 'postoperative', list(reversed(post)))
    assert derive(tmp_path, postoperative_mode=mode) == expected


def test_legacy_require_baseline_flag_does_not_invent_a_baseline(tmp_path):
    write_operations(tmp_path, [[1, 0, 60, '']])
    write_readings(tmp_path, 'postoperative', [(90, 1)])
    result = derive(tmp_path, require_baseline=False)
    assert result['stage'] is None
    assert result['reason'] == 'no_valid_preoperative_baseline'
    assert 'baseline_mg_dl' not in result
    assert result['operations'][1]['postoperative_samples'] == 1


@pytest.mark.parametrize('bad_value', ['', 'NA', 'nan', 'inf', '0', '-1'])
def test_invalid_postoperative_values_never_establish_stage0(tmp_path, bad_value):
    write_operations(tmp_path, [[1, 0, 60, '']])
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(90, bad_value)])
    result = derive(tmp_path)
    assert result['stage'] is None
    assert result['reason'] == 'no_postoperative_creatinine_in_window'
    assert result['postoperative_samples'] == 0


def test_legacy_positional_config_construction_preserves_appended_default():
    options = ClinicalLabelConfig('kreatinine', 'mg/dL', 'preoperative_min', 24, 'kdigo_2012', True, False)
    assert options.postoperative_mode == 'last'
    assert options.require_baseline is False
