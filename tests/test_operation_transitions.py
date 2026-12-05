"""Synthetic checks for indexed phase transitions and export roundtrips."""

import csv

import pytest

from src.preprocessing.operation_metadata import load_operation_windows
from src.preprocessing.parameters.extractor import extract_parameters
from src.preprocessing.parameters.timeline import build_timeline


def test_explicit_transition_starts_the_next_operations_local_preoperative_period():
    timeline = build_timeline([{
        'operation_start': [100, 300],
        'operation_end': [200, 400],
        'postoperative_end': [250, 450],
    }])

    assert timeline.phase_at(249) == ('postoperative', 1)
    assert timeline.phase_at(250) == ('preoperative', 2)
    assert timeline.phase_at(299) == ('preoperative', 2)
    assert timeline.phase_at(300) == ('intraoperative', 2)
    assert timeline.phase_at(450) is None
    first, second = timeline.operations
    assert first.postoperative_transition == 250
    assert first.transition_status == 'explicit'
    assert first.preoperative_start is None
    assert second.preoperative_start == 250


def _read(path):
    with path.open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def _extract(root, mode, parameter_tail='', *, untimed=False):
    config = root / 'parameters.ini'
    config.write_text(f'''[settings]
operation_mode = {mode}
postoperative_mode = each
[timestamps]
fields = clock
[boundary.operation_start]
fields = marker
phrases = begin procedure
[boundary.operation_end]
fields = marker
phrases = end procedure
[boundary.postoperative_end]
fields = marker
phrases = transition
[boundary.admission_start]
fields = marker
phrases = enter admission
[boundary.admission_end]
fields = marker
phrases = leave admission
[parameter.reading]
phase = preoperative, intraoperative, postoperative
source_fields = reading
type = numeric
unit = arbitrary
timed = true
''' + parameter_tail, encoding='utf8')
    source = root / 'ref_synthetic.csv'
    with source.open('w', encoding='utf8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['clock', 'marker', 'reading'])
        writer.writerows([
            [100, 'enter admission', ''], [130, '', 10],
            [160, 'begin procedure', 20], [220, 'end procedure', 30],
            [250, '', 31], [280, 'transition', 40], [399, '', 41],
            [400, 'begin procedure', 50], [460, 'end procedure', 60],
            [519, '', 61], [520, 'transition', 99], [600, 'leave admission', ''],
        ])
        if untimed:
            writer.writerow(['', '', 7])
    output = root / 'output'
    extract_parameters([source], output, config)
    return output


@pytest.mark.parametrize('mode', ['independent', 'combined'])
def test_views_select_indexed_local_preop_without_pooling_patient_predictors(tmp_path, mode):
    output = _extract(tmp_path, mode)
    canonical = _read(output / 'preoperative/ref_synthetic.csv')
    assert [(row['value'], row['operation_id']) for row in canonical] == [
        ('10', ''), ('40', '2'), ('41', '2'),
    ]
    if mode == 'independent':
        first = output / 'views/operations/operation_001'
        second = output / 'views/operations/operation_002'
        assert [row['value'] for row in _read(first / 'preoperative/ref_synthetic.csv')] == ['10']
        first_postoperative = _read(first / 'postoperative/ref_synthetic.csv')
        assert [row['value'] for row in first_postoperative] == ['30', '31']
        assert [row['value'] for row in _read(second / 'preoperative/ref_synthetic.csv')] == ['40', '41']
    else:
        combined = output / 'views/combined'
        assert [row['value'] for row in _read(combined / 'preoperative/ref_synthetic.csv')] == ['10']


def test_export_retains_transition_evidence_and_selected_common_clock(tmp_path):
    output = _extract(tmp_path, 'independent')
    operations = _read(output / 'operations.csv')
    assert [row['preoperative_start_minutes'] for row in operations] == ['', '2']
    assert [row['postoperative_transition_minutes'] for row in operations] == ['2', '6']
    assert [row['transition_status'] for row in operations] == ['explicit', 'explicit']
    selected = output / 'views/operations/operation_002'
    window, = _read(selected / 'operations.csv')
    summary, = _read(selected / 'summary.csv')
    assert window['operation_id'] == summary['selected_operation_id'] == '2'
    for column, value in {
        'preoperative_start_minutes': '2', 'operation_start_minutes': '4',
        'operation_end_minutes': '5', 'postoperative_end_minutes': '6',
        'postoperative_transition_minutes': '6', 'transition_status': 'explicit',
    }.items():
        assert window[column] == summary[column] == value
    assert [row['time_minutes'] for row in _read(selected / 'preoperative/ref_synthetic.csv')] == ['2', '3.98333333333']


@pytest.mark.parametrize('summary_only', [False, True])
def test_selected_operation_roundtrip_preserves_id_lower_bound_and_transition(tmp_path, summary_only):
    output = _extract(tmp_path, 'independent')
    selected = output / 'views/operations/operation_002'
    if summary_only:
        (selected / 'operations.csv').unlink()
    window, = load_operation_windows(selected, ['ref_synthetic'])['ref_synthetic']
    assert window.operation_id == 2
    assert window.preoperative_start == 2
    assert (window.start, window.end, window.postoperative_end) == (4, 5, 6)
    assert window.postoperative_transition == 6
    assert window.transition_status == 'explicit'


def test_untimed_parameters_use_acquisition_phase_when_a_timestamp_is_known(tmp_path):
    output = _extract(tmp_path, 'independent', '''[parameter.static]
phase = preoperative
source_fields = reading
type = numeric
unit = arbitrary
timed = false
''', untimed=True)
    rows = _read(output / 'preoperative/ref_synthetic.csv')
    assert {(row['value'], row['operation_id']) for row in rows if row['parameter_id'] == 'static'} == {
        ('7', ''), ('10', ''), ('40', '2'), ('41', '2'),
    }
    second = output / 'views/operations/operation_002/preoperative/ref_synthetic.csv'
    assert [row['value'] for row in _read(second) if row['parameter_id'] == 'static'] == ['40', '41']


def test_each_view_rederives_from_its_local_rows_and_passes_context_bounds(tmp_path, monkeypatch):
    from src.preprocessing.parameters import derivation

    contexts = []

    def local_probe(context, parameter):
        rows = [row for row in context.rows['preoperative'] if row['parameter_id'] == 'reading']
        contexts.append((dict(context.boundaries), [(row['value'], row['operation_id']) for row in rows]))
        return derivation.DerivedValue(float(rows[-1]['value']), 'derived:reading', 'derived_probe') if rows else None

    monkeypatch.setitem(derivation._REGISTRY, 'local_probe', local_probe)
    output = _extract(tmp_path, 'independent', '''[parameter.local]
phase = preoperative
source_fields =
type = numeric
unit = arbitrary
timed = false
derive = local_probe
''')
    second = output / 'views/operations/operation_002/preoperative/ref_synthetic.csv'
    row, = [row for row in _read(second) if row['parameter_id'] == 'local']
    assert row['value'] == '41'
    assert row['operation_id'] == '2'
    bounds, rows = next(item for item in contexts if item[0].get('selected_operation_id') == 2)
    assert bounds['preoperative_start_minutes'] == 2
    assert bounds['operation_start_minutes'] == 4
    assert bounds['operation_start'] == 400
    assert bounds['operation_end'] == 460
    assert rows == [('40', '2'), ('41', '2')]
    canonical = _read(output / 'preoperative/ref_synthetic.csv')
    assert [row['value'] for row in canonical if row['parameter_id'] == 'local'] == ['10']


def test_selected_view_derivation_failure_preserves_existing_canonical_outputs(tmp_path, monkeypatch):
    from src.preprocessing.parameters import derivation

    def failing_local_rule(context, parameter):
        if context.boundaries.get('selected_operation_id') == 2:
            raise ValueError('synthetic selected derivation failure')

    monkeypatch.setitem(derivation._REGISTRY, 'local_failure', failing_local_rule)
    output = tmp_path / 'output'
    protected = output / 'preoperative/ref_synthetic.csv'
    protected.parent.mkdir(parents=True)
    protected.write_text('previous synthetic observations\n', encoding='utf8')
    summary = output / 'summary.csv'
    summary.write_text('previous synthetic summary\n', encoding='utf8')
    before = {path.relative_to(output): path.read_bytes() for path in output.rglob('*') if path.is_file()}
    with pytest.raises(ValueError, match='synthetic selected derivation failure'):
        _extract(tmp_path, 'independent', '''[parameter.failure]
phase = preoperative
source_fields =
type = numeric
unit = arbitrary
timed = false
derive = local_failure
''')
    assert {path.relative_to(output): path.read_bytes() for path in output.rglob('*') if path.is_file()} == before
