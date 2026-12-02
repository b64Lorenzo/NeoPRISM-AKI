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


def write_operations(root, rows):
    with (root / 'operations.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(OPERATION_COLUMNS)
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
    return derive_labels(root, ['p1'], ClinicalLabelConfig(creatinine_unit='mg/dL', **kwargs))['p1']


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

    assert result['stage'] == 0
    assert result['status'] == 'determined'
    assert result['postoperative_mode'] == 'last'
    assert result['operation_count'] == 2
    assert result['assessed_operations'] == 2
    assert result['highest_observed_stage'] == 2
    assert list(result['operations']) == [1, 2]
    for identifier, stage in [(1, 2), (2, 0)]:
        episode = result['operations'][identifier]
        assert episode['operation_id'] == identifier
        assert episode['stage'] == stage
        assert episode['reason'] == 'creatinine_only'
        assert episode['baseline_mg_dl'] == 1
        assert episode['postoperative_samples'] == 1


@pytest.mark.parametrize('mode, expected_stage, expected_status', [
    ('last', 0, 'determined'),
    ('each', None, 'per_operation'),
    ('combined', 2, 'determined'),
])
def test_selection_helper_is_pure_and_preserves_every_operation(mode, expected_stage, expected_status):
    from src.preprocessing.inputsModel.clinical_labels import select_operation_results
    operations = {
        2: {'stage': 0, 'status': 'determined', 'reason': 'external_adjudicated'},
        1: {'stage': 2, 'status': 'determined', 'reason': 'external_adjudicated'},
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
        1: {'stage': known_stage, 'status': 'determined', 'reason': 'creatinine_only'},
        2: {'stage': None, 'status': 'unknown', 'reason': 'operation_end_missing'},
    }, 'combined')
    assert result['stage'] == expected
    assert result['status'] == ('unknown' if expected is None else 'determined')
    assert result['highest_observed_stage'] == known_stage
    assert result['assessed_operations'] == 1
    assert result['operations'][2]['stage'] is None


@pytest.mark.parametrize('mode', ['last', 'each', 'combined'])
def test_empty_selection_remains_unknown(mode):
    from src.preprocessing.inputsModel.clinical_labels import select_operation_results
    result = select_operation_results({}, mode)
    assert result['stage'] is None
    assert result['status'] == 'unknown'
    assert result['operations'] == {}
    assert result['highest_observed_stage'] is None
    assert result['operation_count'] == result['assessed_operations'] == 0


@pytest.mark.parametrize('mode, expected_stage', [('each', None), ('combined', 2)])
def test_derivation_reuses_operation_selection_modes(tmp_path, mode, expected_stage):
    write_operations(tmp_path, [[1, 0, 60, ''], [2, 300, 360, 500]])
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(90, 2), (390, 1)])
    result = derive(tmp_path, postoperative_mode=mode)
    assert result['stage'] == expected_stage
    assert result['operations'][1]['stage'] == 2
    assert result['operations'][2]['stage'] == 0
    if mode == 'each':
        assert result['status'] == 'per_operation'
        assert result['reason'] == 'operation_specific_results'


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
    assert [episode['baseline_mg_dl'] for episode in result['operations'].values()] == [1, 1]
    assert [episode['stage'] for episode in result['operations'].values()] == [0, 0]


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

    assert [episode['baseline_mg_dl'] for episode in default['operations'].values()] == [1, 1]
    assert [episode['baseline_mg_dl'] for episode in included['operations'].values()] == [0.8, 0.2]
    assert [episode['stage'] for episode in included['operations'].values()] == [0, 2]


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
                            operation_id=operation_id)
            for phase, t, value, operation_id in readings]
    monkeypatch.setattr(clinical_labels, 'load_observations', lambda *_: (rows, ['p1']))

    result = derive(tmp_path, include_intraoperative_baseline=True)

    assert [episode['stage'] for episode in result['operations'].values()] == [0, 0]
    assert [episode['postoperative_samples'] for episode in result['operations'].values()] == [1, 1]
    assert [episode['baseline_mg_dl'] for episode in result['operations'].values()] == [1, 1]


@pytest.mark.parametrize('strategy', ['preoperative_last', 'previous_lowest'])
def test_cross_window_point6_to_point95_does_not_create_stage1(tmp_path, strategy):
    write_operations(tmp_path, [[1, 0, 60, ''], [2, 300, 360, 500]])
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(90, 0.6), (390, 0.95)])
    result = derive(tmp_path, baseline_strategy=strategy, postoperative_mode='combined')
    assert result['stage'] == 0
    assert [episode['stage'] for episode in result['operations'].values()] == [0, 0]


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


@pytest.mark.parametrize('early_value, expected_stage', [(1, None), (2, None), (3, 3)])
def test_combined_derivation_keeps_missing_period_unknown_with_stage3_ceiling(
        tmp_path, early_value, expected_stage):
    write_operations(tmp_path, [[1, 0, 60, ''], [2, 300, 360, 500]])
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(90, early_value)])
    result = derive(tmp_path, postoperative_mode='combined')
    assert result['stage'] == expected_stage
    assert result['highest_observed_stage'] == {1: 0, 2: 2, 3: 3}[early_value]
    assert result['assessed_operations'] == 1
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
    assert result['stage'] == 0
    assert [episode['stage'] for episode in result['operations'].values()] == [0, 0]


def test_each_operation_horizon_is_relative_to_its_own_end(tmp_path):
    write_operations(tmp_path, [[1, 0, 60, ''], [2, 300, 360, 500]])
    write_readings(tmp_path, 'preoperative', [(-60, 1)])
    write_readings(tmp_path, 'postoperative', [(60, 1), (360, 1), (420, 2), (420.001, 3)])
    result = derive(tmp_path, window_hours=1)
    assert result['stage'] == 2
    assert [episode['postoperative_samples'] for episode in result['operations'].values()] == [1, 2]


def test_selected_second_operation_uses_original_preoperative_baseline_and_id(tmp_path):
    write_operations(tmp_path, [[2, 300, 360, 500]])
    (tmp_path / 'summary.csv').write_text(
        'patient_id,operation_count,original_operation_count,selected_operation_id\np1,1,2,2\n')
    write_readings(tmp_path, 'preoperative', [(-60, 1), (290, 0.1)])
    write_readings(tmp_path, 'postoperative', [(90, 3), (390, 1)])
    result = derive(tmp_path)
    assert result['stage'] == 0
    assert list(result['operations']) == [2]
    assert result['operation_count'] == 1
    assert result['baseline_mg_dl'] == 1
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
    write_readings(tmp_path, 'postoperative', [(90, 3)])
    result = derive(tmp_path, require_baseline=False)
    assert result['stage'] is None
    assert result['reason'] == 'no_valid_preoperative_baseline'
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
