import csv
from dataclasses import FrozenInstanceError

import pytest

COLUMNS = [
    'patient_id', 'operation_id', 'operation_start_minutes',
    'operation_end_minutes', 'postoperative_end_minutes',
]


def write_operations(root, rows, columns=COLUMNS):
    with (root / 'operations.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def load_windows(root, patients=('p1',)):
    from src.preprocessing.operation_metadata import load_operation_windows
    return load_operation_windows(root, iter(patients))


def test_sorted_windows_preserve_ids_and_cap_blank_postoperative_end(tmp_path):
    write_operations(tmp_path, [
        ['p1', 2, 300, 360, 500],
        ['p1', 1, 0, 60, ''],
    ])

    windows = load_windows(tmp_path)['p1']

    assert isinstance(windows, tuple)
    assert [(w.operation_id, w.start, w.end, w.postoperative_end, w.provenance)
            for w in windows] == [
                (1, 0.0, 60.0, 300.0, 'operations'),
                (2, 300.0, 360.0, 500.0, 'operations'),
            ]
    with pytest.raises(FrozenInstanceError):
        windows[0].end = 70


@pytest.mark.parametrize('bad_id', ['0', '-1', '+1', '01', '1.0', ' 1', '١', ''])
def test_operation_ids_must_be_positive_canonical_integers(tmp_path, bad_id):
    write_operations(tmp_path, [['p1', bad_id, 0, 60, '']])
    with pytest.raises(ValueError, match='operation_id'):
        load_windows(tmp_path)


@pytest.mark.parametrize('column', COLUMNS[2:])
@pytest.mark.parametrize('bad_time', ['nan', 'inf', '-inf', 'not-a-time'])
def test_operation_timestamps_must_be_finite_when_present(tmp_path, column, bad_time):
    row = dict(zip(COLUMNS, ['p1', '1', '0', '60', '100']))
    row[column] = bad_time
    write_operations(tmp_path, [[row[key] for key in COLUMNS]])
    with pytest.raises(ValueError, match=column):
        load_windows(tmp_path)


@pytest.mark.parametrize('missing_column', COLUMNS)
def test_operation_table_requires_complete_header(tmp_path, missing_column):
    write_operations(tmp_path, [], [column for column in COLUMNS if column != missing_column])
    with pytest.raises(ValueError, match='operations.csv'):
        load_windows(tmp_path)


@pytest.mark.parametrize('rows', [
    [[1, 0, 60, ''], [1, 300, 360, '']],
    [[1, 60, 60, '']],
    [[1, 70, 60, '']],
    [[1, 0, 60, 59]],
    [[1, 300, 360, ''], [2, 0, 60, '']],
    [[1, 0, 60, ''], [2, 0, 90, '']],
    [[1, 0, 301, ''], [2, 300, 360, '']],
    [[1, 0, 60, 301], [2, 300, 360, '']],
    [[1, 0, '', ''], [2, 300, 360, '']],
    [[1, '', 60, ''], [2, 300, 360, '']],
])
def test_contradictory_or_nonfinal_incomplete_windows_are_rejected(tmp_path, rows):
    write_operations(tmp_path, [['p1', *row] for row in rows])
    with pytest.raises(ValueError):
        load_windows(tmp_path)


def test_incomplete_final_operation_retains_unknown_boundaries(tmp_path):
    write_operations(tmp_path, [['p1', 1, 0, 60, ''], ['p1', 2, 300, '', '']])
    first, final = load_windows(tmp_path)['p1']
    assert first.postoperative_end == 300
    assert (final.start, final.end, final.postoperative_end) == (300, None, None)


def test_adjacent_windows_and_explicit_empty_postoperative_period_are_valid(tmp_path):
    write_operations(tmp_path, [['p1', 1, 0, 60, 60], ['p1', 2, 60, 100, '']])
    assert [window.operation_id for window in load_windows(tmp_path)['p1']] == [1, 2]


def test_legacy_summary_end_only_preserves_unknown_start(tmp_path):
    (tmp_path / 'summary.csv').write_text('patient_id,operation_end_minutes\np1,60\n')
    windows = load_windows(tmp_path, ('p1', 'absent'))
    window, = windows['p1']
    assert (window.operation_id, window.start, window.end, window.postoperative_end,
            window.provenance) == (1, None, 60, None, 'legacy_summary')
    assert windows['absent'] == ()


def test_absent_metadata_does_not_invent_an_operation(tmp_path):
    assert load_windows(tmp_path) == {'p1': ()}


def test_summary_multiple_operations_without_index_is_unsafe(tmp_path):
    (tmp_path / 'summary.csv').write_text(
        'patient_id,operation_count,operation_start_minutes,operation_end_minutes\np1,2,0,60\n')
    with pytest.raises(ValueError, match='operations.csv'):
        load_windows(tmp_path)


def test_summary_explicit_zero_operations_remains_empty(tmp_path):
    (tmp_path / 'summary.csv').write_text('patient_id,operation_count\np1,0\n')
    assert load_windows(tmp_path) == {'p1': ()}


def test_operations_are_authoritative_over_legacy_scalars_and_absent_patient(tmp_path):
    write_operations(tmp_path, [['p1', 2, 300, '', '']])
    (tmp_path / 'summary.csv').write_text(
        'patient_id,operation_start_minutes,operation_end_minutes\n'
        'p1,broken,60\np2,0,60\n')
    windows = load_windows(tmp_path, ('p1', 'p2'))
    assert windows['p1'][0].operation_id == 2
    assert windows['p1'][0].end is None
    assert windows['p2'] == ()


@pytest.mark.parametrize('count', ['0', '2', '1.0', 'nan', ''])
def test_summary_operation_count_must_match_index_rows(tmp_path, count):
    write_operations(tmp_path, [['p1', 2, 300, 360, '']])
    (tmp_path / 'summary.csv').write_text(f'patient_id,operation_count\np1,{count}\n')
    with pytest.raises(ValueError, match='operation_count'):
        load_windows(tmp_path)


def test_selected_view_preserves_original_id_without_requiring_all_original_rows(tmp_path):
    write_operations(tmp_path, [['p1', 2, 300, 360, 500]])
    (tmp_path / 'summary.csv').write_text(
        'patient_id,operation_count,original_operation_count,selected_operation_id\np1,1,3,2\n')
    assert [window.operation_id for window in load_windows(tmp_path)['p1']] == [2]


@pytest.mark.parametrize('indexed', [True, False])
def test_duplicate_summary_patient_records_are_rejected(tmp_path, indexed):
    if indexed:
        write_operations(tmp_path, [['p1', 1, 0, 60, '']])
    (tmp_path / 'summary.csv').write_text('patient_id,operation_end_minutes\np1,60\np1,60\n')
    with pytest.raises(ValueError, match='Duplicate.*patient'):
        load_windows(tmp_path)


@pytest.mark.parametrize('content', [
    'patient_id,patient_id,operation_id,operation_start_minutes,operation_end_minutes,postoperative_end_minutes\np1,p1,1,0,60,\n',
    'patient_id,operation_id,operation_start_minutes,operation_end_minutes,postoperative_end_minutes\n,1,0,60,\n',
    'patient_id,operation_id,operation_start_minutes,operation_end_minutes,postoperative_end_minutes\np1,1,0,60\n',
    'patient_id,operation_id,operation_start_minutes,operation_end_minutes,postoperative_end_minutes\np1,1,0,60,,unexpected\n',
])
def test_structurally_corrupt_operation_records_are_rejected(tmp_path, content):
    (tmp_path / 'operations.csv').write_text(content)
    with pytest.raises(ValueError, match='operations.csv'):
        load_windows(tmp_path)


def test_known_postoperative_cap_cannot_precede_incomplete_operation_start(tmp_path):
    write_operations(tmp_path, [['p1', 1, 300, '', 299]])
    with pytest.raises(ValueError):
        load_windows(tmp_path)


def test_duplicate_summary_headers_are_not_silently_overwritten(tmp_path):
    (tmp_path / 'summary.csv').write_text('patient_id,operation_count,operation_count\np1,2,1\n')
    with pytest.raises(ValueError, match='summary.csv'):
        load_windows(tmp_path)


def test_legacy_missing_boundaries_are_not_filled_from_sample_times(tmp_path):
    (tmp_path / 'summary.csv').write_text(
        'patient_id,operation_count,operation_start_minutes,operation_end_minutes\np1,1,,\n')
    window, = load_windows(tmp_path)['p1']
    assert (window.start, window.end, window.postoperative_end) == (None, None, None)
    assert window.provenance == 'legacy_summary'


def test_optional_status_column_does_not_replace_boundaries(tmp_path):
    write_operations(tmp_path, [['p1', 2, 300, '', '', 'incomplete']], [*COLUMNS, 'status'])
    window, = load_windows(tmp_path)['p1']
    assert window.start == 300
    assert window.end is None


@pytest.mark.parametrize('column', COLUMNS[2:])
def test_legacy_timestamps_remain_finite_when_present(tmp_path, column):
    (tmp_path / 'summary.csv').write_text(f'patient_id,{column}\np1,nan\n')
    with pytest.raises(ValueError, match=column):
        load_windows(tmp_path)


EXTENDED_COLUMNS = [*COLUMNS, 'preoperative_start_minutes',
                    'postoperative_transition_minutes', 'transition_status']


@pytest.mark.parametrize('changes', [
    {'transition_status': 'verified'},
    {'transition_status': 'explicit', 'postoperative_transition_minutes': ''},
    {'transition_status': 'unverified'},
    {'transition_status': 'next_operation_start'},
    {'transition_status': 'admission_end'},
    {'preoperative_start_minutes': 1},
    {'preoperative_start_minutes': 'nan'},
    {'postoperative_transition_minutes': 'nan'},
    {'postoperative_transition_minutes': 59},
    {'postoperative_transition_minutes': 99},
    {'postoperative_end_minutes': '', 'transition_status': 'admission_end',
     'postoperative_transition_minutes': ''},
    {'operation_end_minutes': ''},
])
def test_extended_transition_metadata_rejects_contradictory_evidence(tmp_path, changes):
    row = dict(zip(EXTENDED_COLUMNS, ['p1', 1, 0, 60, 100, '', 100, 'explicit']))
    row.update(changes)
    write_operations(tmp_path, [[row[column] for column in EXTENDED_COLUMNS]], EXTENDED_COLUMNS)
    with pytest.raises(ValueError):
        load_windows(tmp_path)


def test_declared_optional_metadata_columns_cannot_be_truncated(tmp_path):
    write_operations(tmp_path, [['p1', 1, 0, 60, 100]], EXTENDED_COLUMNS)
    with pytest.raises(ValueError, match='operations.csv'):
        load_windows(tmp_path)


def test_verified_admission_bounds_roundtrip_on_the_common_clock(tmp_path):
    columns = [*COLUMNS, 'admission_start_minutes', 'admission_end_minutes', 'admission_status']
    write_operations(tmp_path, [['p1', 1, 0, 60, 100, -30, 200, 'verified']], columns)

    window, = load_windows(tmp_path)['p1']

    assert (window.admission_start_minutes, window.admission_end_minutes,
            window.admission_status) == (-30, 200, 'verified')


def test_legacy_operation_metadata_does_not_invent_verified_admission(tmp_path):
    write_operations(tmp_path, [['p1', 1, 0, 60, 100]])

    window, = load_windows(tmp_path)['p1']

    assert window.admission_start_minutes is None
    assert window.admission_end_minutes is None
    assert window.admission_status == 'unverified'


def test_legacy_next_start_cap_is_labeled_fallback_not_explicit_transition(tmp_path):
    write_operations(tmp_path, [['p1', 1, 0, 60, ''], ['p1', 2, 300, 360, '']])
    first, final = load_windows(tmp_path)['p1']
    assert first.postoperative_end == 300
    assert first.postoperative_transition is None
    assert first.transition_status == 'next_operation_start'
    assert final.preoperative_start == 300
    assert final.postoperative_end is None
    assert final.postoperative_transition is None
    assert final.transition_status == 'unverified'


def test_legacy_finite_cap_does_not_assert_transition_evidence(tmp_path):
    write_operations(tmp_path, [['p1', 1, 0, 60, 100]])
    window, = load_windows(tmp_path)['p1']
    assert window.postoperative_end == 100
    assert window.postoperative_transition is None
    assert window.transition_status == 'unverified'


def test_final_next_operation_fallback_requires_a_later_original_operation(tmp_path):
    write_operations(tmp_path, [['p1', 1, 0, 60, 100, '', '', 'next_operation_start']], EXTENDED_COLUMNS)
    (tmp_path / 'summary.csv').write_text(
        'patient_id,operation_count,original_operation_count\np1,1,1\n', encoding='utf8')

    with pytest.raises(ValueError, match='later original operation'):
        load_windows(tmp_path)


def test_final_next_operation_fallback_rejects_unknown_original_count(tmp_path):
    write_operations(tmp_path, [['p1', 1, 0, 60, 100, '', '', 'next_operation_start']], EXTENDED_COLUMNS)
    (tmp_path / 'summary.csv').write_text(
        'patient_id,operation_count\np1,1\n', encoding='utf8')

    with pytest.raises(ValueError, match='later original operation'):
        load_windows(tmp_path)


def test_selected_view_can_retain_next_operation_fallback_with_a_later_original_id(tmp_path):
    write_operations(tmp_path, [['p1', 2, 300, 360, 500, '', '', 'next_operation_start']], EXTENDED_COLUMNS)
    (tmp_path / 'summary.csv').write_text(
        'patient_id,operation_count,original_operation_count,selected_operation_id\np1,1,3,2\n',
        encoding='utf8')

    window, = load_windows(tmp_path)['p1']

    assert window.operation_id == 2
    assert window.postoperative_end == 500
    assert window.transition_status == 'next_operation_start'


def test_fallback_next_start_provenance_must_agree_with_the_next_start(tmp_path):
    write_operations(tmp_path, [
        ['p1', 1, 0, 60, 100, '', '', 'next_operation_start'],
        ['p1', 2, 300, 360, '', '', '', 'unverified'],
    ], EXTENDED_COLUMNS)
    with pytest.raises(ValueError, match='next operation start'):
        load_windows(tmp_path)


def test_summary_from_multiple_operations_requires_selected_identity_without_index(tmp_path):
    (tmp_path / 'summary.csv').write_text(
        'patient_id,operation_count,original_operation_count,operation_start_minutes,operation_end_minutes\n'
        'p1,1,2,300,360\n')
    with pytest.raises(ValueError, match='selected_operation_id'):
        load_windows(tmp_path)


@pytest.mark.parametrize('selected_id', ['1', '02', '3'])
def test_indexed_selected_identity_must_be_canonical_and_match_the_window(tmp_path, selected_id):
    write_operations(tmp_path, [['p1', 2, 300, 360, 500]])
    (tmp_path / 'summary.csv').write_text(
        'patient_id,operation_count,original_operation_count,selected_operation_id\n'
        f'p1,1,2,{selected_id}\n')
    with pytest.raises(ValueError, match='selected_operation_id'):
        load_windows(tmp_path)
