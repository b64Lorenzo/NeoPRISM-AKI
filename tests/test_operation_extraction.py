"""Synthetic multi-operation CSV integration fixtures."""
import csv

import pytest

from src.preprocessing.inputsModel.clinical_labels import (
    ClinicalLabelConfig,
    derive_labels,
)
from src.preprocessing.parameters.config import load_config
from src.preprocessing.parameters.extractor import extract_parameters


def parameter_config(path, settings=''):
    path.write_text(f'''[settings]
{settings}
[timestamps]
fields = unixtime
[boundary.operation_start]
fields = epic.EVENTS.EVENT
phrases = operation start
[boundary.operation_end]
fields = epic.EVENTS.EVENT
phrases = operation end
[boundary.admission_start]
fields = epic.EVENTS.EVENT
phrases = admission start
[boundary.admission_end]
fields = epic.EVENTS.EVENT
phrases = admission end
[parameter.reading]
phase = preoperative, intraoperative, postoperative
source_fields = reading
type = numeric
timed = true
''', encoding='utf8')
    return path


def records(path, rows):
    with path.open('w', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['unixtime', 'epic.EVENTS.EVENT', 'reading'])
        writer.writerows(rows)
    return path


def table(path):
    with path.open(newline='', encoding='utf8') as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize('name', ['operation_mode', 'postoperative_mode', 'admission_consistency'])
def test_invalid_operation_setting_is_rejected(tmp_path, name):
    with pytest.raises(ValueError, match=name):
        load_config(parameter_config(tmp_path / 'parameters.ini', f'{name} = invalid'))


def test_operation_modes_are_explicit_and_backward_compatible(tmp_path):
    config = load_config(parameter_config(tmp_path / 'parameters.ini'))
    assert config.operation_mode == 'combined'
    assert config.postoperative_mode == 'last'
    assert config.admission_consistency == 'if_present'
    assert config.boundaries['admission_start'].fields == ('epic.EVENTS.EVENT',)
    assert config.boundaries['admission_start'].phrases == ('admission start',)


def test_non_epic_namespaced_source_field_is_extracted(tmp_path):
    config_path = parameter_config(tmp_path / 'parameters.ini')
    config_text = config_path.read_text(encoding='utf8')
    config_text = config_text.replace(
        '[parameter.reading]\nphase = preoperative, intraoperative, postoperative\n'
        'source_fields = reading\ntype = numeric\ntimed = true\n',
        '[parameter.adm_deceased]\nphase = unphased\n'
        'source_fields = q_umcg_aki_marco.adm_deceased\n'
        'type = str\ntimed = false\n',
    )
    config_path.write_text(config_text, encoding='utf8')
    source = tmp_path / 'ref_synthetic.csv'
    with source.open('w', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'unixtime', 'epic.EVENTS.EVENT',
            'q_umcg_aki_marco.adm_deceased',
        ])
        writer.writerows([
            [100, 'admission start', ''],
            [160, 'operation start', ''],
            [220, 'operation end', 'synthetic-value'],
            [400, 'admission end', ''],
        ])

    output = tmp_path / 'extracted'
    extract_parameters([source], output, config_path)

    rows = table(output / 'unphased' / 'ref_synthetic.csv')
    assert len(rows) == 1
    assert rows[0]['parameter_id'] == 'adm_deceased'
    assert rows[0]['source_field'] == 'q_umcg_aki_marco.adm_deceased'
    assert rows[0]['value'] == 'synthetic-value'


def two_operations(root):
    first = records(root / 'ref_synthetic.csv', [
        [100, 'admission start', ''], [130, '', 10],
        [160, 'operation start', 20], [220, 'operation end', 30],
        [250, '', 31], [400, 'admission end', ''],
    ])
    second = records(root / 'ref_synthetic_part_1.csv', [
        [400, 'admission end', ''], [340, 'operation end', 50],
        [280, 'operation start', 40], [100, 'admission start', ''],
    ])
    return first, second


def test_family_keeps_two_alternating_operations_and_postoperative_periods(tmp_path):
    sources = two_operations(tmp_path)
    output = tmp_path / 'extracted'
    result = extract_parameters(sources, output, parameter_config(tmp_path / 'parameters.ini'))
    def readings(phase):
        return [r for r in table(output / phase / 'ref_synthetic.csv') if r['parameter_id'] == 'reading']
    assert [r['value'] for r in readings('preoperative')] == ['10']
    assert [r['value'] for r in readings('intraoperative')] == ['20', '40']
    assert [r['value'] for r in readings('postoperative')] == ['30', '31', '50']
    assert [r['operation_id'] for r in readings('intraoperative')] == ['1', '2']
    assert [r['operation_id'] for r in readings('postoperative')] == ['1', '1', '2']
    summary = table(output / 'summary.csv')[0]
    assert summary['operation_count'] == '2'
    assert summary['admission_status'] == 'verified'
    operations = table(output / 'operations.csv')
    assert [r['operation_start_minutes'] for r in operations] == ['0', '2']
    assert [r['operation_end_minutes'] for r in operations] == ['1', '3']
    assert [r['postoperative_end_minutes'] for r in operations] == ['2', '4']
    assert result['operations'] == 2


def test_later_admission_conflict_does_not_overwrite_existing_outputs(tmp_path):
    valid = records(tmp_path / 'ref_alpha.csv', [
        [100, 'admission start', ''], [160, 'operation start', 20],
        [220, 'operation end', 30], [400, 'admission end', ''],
    ])
    conflict = records(tmp_path / 'ref_zeta.csv', [
        [100, 'admission start', ''], [101, 'admission start', ''],
        [160, 'operation start', 20], [220, 'operation end', 30],
    ])
    output = tmp_path / 'extracted'
    phase_output = output / 'preoperative' / 'ref_alpha.csv'
    phase_output.parent.mkdir(parents=True)
    phase_output.write_text('stale family output\n', encoding='utf8')
    summary = output / 'summary.csv'
    summary.write_text('stale summary\n', encoding='utf8')

    with pytest.raises(ValueError, match='admission'):
        extract_parameters([valid, conflict], output, parameter_config(tmp_path / 'parameters.ini'))

    assert phase_output.read_text(encoding='utf8') == 'stale family output\n'
    assert summary.read_text(encoding='utf8') == 'stale summary\n'


def test_admission_conflict_producer_logs_only_allowlisted_metadata(tmp_path, monkeypatch):
    import re

    from src.utils import logger

    log_path = tmp_path / 'logs/pipeline.log'
    monkeypatch.setattr(logger, 'LOG_FILE', log_path)
    source = records(tmp_path / 'ref_synthetic.csv', [
        [100, 'admission start', ''], [101, 'admission start', ''],
        [160, 'operation start', 20], [220, 'operation end', 30],
    ])

    with pytest.raises(ValueError, match='admission'):
        extract_parameters(
            [source], tmp_path / 'extracted', parameter_config(tmp_path / 'parameters.ini')
        )

    content = log_path.read_text(encoding='utf8')
    lines = content.splitlines()
    assert len(lines) == 1
    timestamp, level, component, message = lines[0].split('|', 3)
    assert re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z', timestamp)
    assert (level, component) == ('ERROR', 'timeline')
    assert message.split() == [
        'admission_marker_conflict',
        'distinct_timestamp_count=2',
        'document_index=1',
        'role=admission_start',
        'scope=within_document',
    ]
    assert 'synthetic' not in content



def test_recognized_boundary_event_without_valid_timestamp_is_rejected(tmp_path):
    source = records(tmp_path / 'ref_synthetic.csv', [
        ['', 'operation start', 20], [160, 'operation start', 21],
        [220, 'operation end', 30],
    ])

    with pytest.raises(ValueError, match='timestamp'):
        extract_parameters([source], tmp_path / 'extracted', parameter_config(tmp_path / 'parameters.ini'))


def test_event_matching_multiple_boundary_roles_is_rejected(tmp_path):
    config = parameter_config(tmp_path / 'parameters.ini').read_text(encoding='utf8')
    (tmp_path / 'parameters.ini').write_text(
        config.replace('phrases = operation start', 'phrases = start'),
        encoding='utf8',
    )
    source = records(tmp_path / 'ref_synthetic.csv', [
        [100, 'admission start', ''], [160, 'operation start', 20],
        [220, 'operation end', 30],
    ])

    with pytest.raises(ValueError, match='multiple boundary roles'):
        extract_parameters([source], tmp_path / 'extracted', tmp_path / 'parameters.ini')


def test_exported_operation_metadata_preserves_verified_admission_bounds():
    from src.preprocessing.parameters.extractor import _operation_metadata
    from src.preprocessing.parameters.timeline import build_timeline

    timeline = build_timeline([{
        'admission_start': [-600], 'admission_end': [12000],
        'operation_start': [0], 'operation_end': [3600],
    }])

    metadata = _operation_metadata(timeline.operations[0], timeline)

    assert metadata['admission_start_minutes'] == '-10'
    assert metadata['admission_end_minutes'] == '200'
    assert metadata['admission_status'] == 'verified'


def test_first_postoperative_mode_preserves_canonical_rows_and_selects_operation_one_view(tmp_path):
    output = tmp_path / 'extracted'
    config_path = parameter_config(tmp_path / 'parameters.ini', '''operation_mode = independent
postoperative_mode = first''')

    config = load_config(config_path)
    extract_parameters(two_operations(tmp_path), output, config_path)

    assert config.postoperative_mode == 'first'
    assert [row['value'] for row in table(output / 'postoperative/ref_synthetic.csv')
            if row['parameter_id'] == 'reading'] == ['30', '31', '50']
    first = output / 'views/operations/operation_001'
    assert [row['value'] for row in table(first / 'postoperative/ref_synthetic.csv')
            if row['parameter_id'] == 'reading'] == ['30', '31']
    summary = table(first / 'summary.csv')[0]
    assert summary['operation_count'] == '1'
    assert summary['original_operation_count'] == '2'
    assert summary['selected_operation_id'] == '1'


def test_independent_views_use_only_indexed_local_preop_and_select_one_operation(tmp_path):
    output = tmp_path / 'extracted'
    extract_parameters(
        two_operations(tmp_path),
        output,
        parameter_config(tmp_path / 'parameters.ini', 'operation_mode = independent\npostoperative_mode = each'),
    )

    def values(view, phase):
        return [r['value'] for r in table(view / phase / 'ref_synthetic.csv') if r['parameter_id'] == 'reading']

    first = output / 'views' / 'operations' / 'operation_001'
    second = output / 'views' / 'operations' / 'operation_002'
    assert values(first, 'preoperative') == ['10']
    assert values(first, 'intraoperative') == ['20']
    assert values(first, 'postoperative') == ['30', '31']
    assert values(second, 'preoperative') == []
    assert values(second, 'intraoperative') == ['40']
    assert values(second, 'postoperative') == ['50']
    first_summary = table(first / 'summary.csv')[0]
    assert first_summary['operation_count'] == '1'
    assert first_summary['original_operation_count'] == '2'
    assert first_summary['selected_operation_id'] == '1'


def test_independent_rerun_removes_stale_operation_views(tmp_path):
    first, second = two_operations(tmp_path)
    other = records(tmp_path / 'ref_other.csv', [
        [100, 'admission start', ''], [160, 'operation start', 10],
        [220, 'operation end', 20], [400, 'admission end', ''],
    ])
    output = tmp_path / 'extracted'
    config = parameter_config(
        tmp_path / 'parameters.ini',
        'operation_mode = independent\npostoperative_mode = each',
    )

    extract_parameters([first, second, other], output, config)
    stale_view = output / 'views' / 'operations' / 'operation_002'
    assert stale_view.is_dir()

    extract_parameters([first], output, config)

    assert (output / 'views' / 'operations' / 'operation_001').is_dir()
    assert not stale_view.exists()
    assert not (
        output / 'views' / 'operations' / 'operation_001' / 'intraoperative' / 'ref_other.csv'
    ).exists()
    assert (output / 'intraoperative' / 'ref_other.csv').is_file()



def test_combined_view_uses_operation_union_and_last_postoperative_period(tmp_path):
    output = tmp_path / 'extracted'
    extract_parameters(
        two_operations(tmp_path),
        output,
        parameter_config(tmp_path / 'parameters.ini', 'operation_mode = combined\npostoperative_mode = last'),
    )

    view = output / 'views' / 'combined'
    assert [r['value'] for r in table(view / 'intraoperative/ref_synthetic.csv') if r['parameter_id'] == 'reading'] == ['20', '40']
    assert [r['value'] for r in table(view / 'postoperative/ref_synthetic.csv') if r['parameter_id'] == 'reading'] == ['50']
    assert [r['operation_id'] for r in table(view / 'intraoperative/ref_synthetic.csv') if r['parameter_id'] == 'reading'] == ['1', '2']


def test_derived_operation_duration_sums_disjoint_intervals(tmp_path):
    config = parameter_config(tmp_path / 'parameters.ini')
    config.write_text(
        config.read_text(encoding='utf8') + '''
[parameter.operation_duration]
phase = intraoperative
source_fields =
type = numeric
unit = minutes
timed = false
derive = operation_duration
''',
        encoding='utf8',
    )
    output = tmp_path / 'extracted'

    extract_parameters(two_operations(tmp_path), output, config)

    rows = table(output / 'intraoperative/ref_synthetic.csv')
    duration = next(row for row in rows if row['parameter_id'] == 'operation_duration')
    assert duration['value'] == '2'
    assert duration['operation_id'] == ''
    combined_rows = table(output / 'views/combined/intraoperative/ref_synthetic.csv')
    combined_duration = next(row for row in combined_rows if row['parameter_id'] == 'operation_duration')
    assert combined_duration['value'] == '2'

    independent_config = parameter_config(
        tmp_path / 'parameters-independent.ini',
        'operation_mode = independent\npostoperative_mode = each',
    )
    independent_config.write_text(
        independent_config.read_text(encoding='utf8') + '''
[parameter.operation_duration]
phase = intraoperative
source_fields =
type = numeric
unit = minutes
timed = false
derive = operation_duration
''',
        encoding='utf8',
    )
    independent_output = tmp_path / 'independent'
    extract_parameters(two_operations(tmp_path), independent_output, independent_config)
    for operation_id in (1, 2):
        operation_rows = table(
            independent_output / 'views' / 'operations' / f'operation_{operation_id:03d}'
            / 'intraoperative/ref_synthetic.csv'
        )
        duration = next(
            row for row in operation_rows if row['parameter_id'] == 'operation_duration'
        )
        assert duration['value'] == '1'
        assert duration['operation_id'] == str(operation_id)


@pytest.mark.parametrize('mode, selected_stage', [
    ('last', None),
    ('each', None),
    ('combined', None),
])
def test_extracted_operation_ids_drive_separate_aki_windows(tmp_path, mode, selected_stage):
    source = records(tmp_path / 'ref_synthetic.csv', [
        [100, 'admission start', ''], [130, '', 1],
        [160, 'operation start', ''], [220, 'operation end', ''],
        [250, '', 2], [280, 'operation start', ''],
        [340, 'operation end', ''], [370, '', 1],
        [400, 'admission end', ''],
    ])
    config = parameter_config(tmp_path / 'parameters.ini')
    text = config.read_text(encoding='utf8').replace('[parameter.reading]', '[parameter.kreatinine]')
    text = text.replace('type = numeric\ntimed = true', 'type = numeric\nunit = mg/dL\ntimed = true')
    config.write_text(text, encoding='utf8')
    output = tmp_path / 'extracted'
    extract_parameters([source], output, config)
    from src.preprocessing.inputsModel.outcomes import EpisodeEvidence
    from src.preprocessing.operation_metadata import load_operation_windows

    windows = load_operation_windows(output, ['ref_synthetic'])
    evidence = {}
    for window in windows['ref_synthetic']:
        if window.end is None:
            raise AssertionError('The synthetic operation fixture must include operation ends')
        followup_end = (window.postoperative_end if window.postoperative_end is not None
                        else window.end + 4320)
        evidence[('ref_synthetic', window.operation_id)] = EpisodeEvidence(
            termination='live', renal_followup_end_minutes=followup_end,
            renal_negative_adequate=True, renal_maximum_ascertained=True,
            provenance='synthetic reviewed coverage',
        )

    result = derive_labels(
        output,
        ['ref_synthetic'],
        ClinicalLabelConfig(
            creatinine_parameter_id='kreatinine', creatinine_unit='mg/dL',
            baseline_strategy='preoperative_last', window_hours=72,
            threshold_profile='neonatal_2017', postoperative_mode=mode,
        ),
        evidence,
    )['ref_synthetic']

    assert [result['operations'][operation_id]['stage'] for operation_id in (1, 2)] == [None, None]
    assert result['operations'][1]['highest_observed_stage'] == 2
    assert result['stage'] == selected_stage
    assert result['operation_count'] == 2
    assert result['operations'][1]['B_i'] == 1
    assert result['operations'][2]['B_i'] is None
    if mode == 'combined':
        assert result['status'] == 'unknown'
        assert result['B_i'] == 1
        assert result['D_i'] is None
        assert result['G_i'] == 0
        assert result['aki_status'] == 'determined'
        assert result['aki_stage_status'] == 'unknown'


def _symlink_or_skip(link, target, *, target_is_directory=False):
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f'symlink creation is unavailable: {error}')


def test_symlinked_views_ancestor_is_rejected_before_stale_cleanup(tmp_path):
    source = records(tmp_path / 'ref_synthetic.csv', [
        [100, 'admission start', ''], [160, 'operation start', 20],
        [220, 'operation end', 30], [400, 'admission end', ''],
    ])
    config = parameter_config(
        tmp_path / 'parameters.ini',
        'operation_mode = independent\npostoperative_mode = each',
    )
    output = tmp_path / 'extracted'
    output.mkdir()
    external_views = tmp_path / 'external_views'
    protected = external_views / 'operations' / 'operation_999' / 'keep.txt'
    protected.parent.mkdir(parents=True)
    protected.write_text('external sentinel\n', encoding='utf8')
    _symlink_or_skip(output / 'views', external_views, target_is_directory=True)

    with pytest.raises(ValueError, match='symbolic link'):
        extract_parameters([source], output, config)

    assert protected.read_text(encoding='utf8') == 'external sentinel\n'


@pytest.mark.parametrize('linked_target', ['patient', 'summary', 'operations'])
def test_symlinked_view_output_files_are_rejected_before_any_view_write(tmp_path, linked_target):
    source = records(tmp_path / 'ref_synthetic.csv', [
        [100, 'admission start', ''], [160, 'operation start', 20],
        [220, 'operation end', 30], [400, 'admission end', ''],
    ])
    config = parameter_config(
        tmp_path / 'parameters.ini',
        'operation_mode = independent\npostoperative_mode = each',
    )
    output = tmp_path / 'extracted'
    view_root = output / 'views' / 'operations' / 'operation_001'
    protected = tmp_path / 'protected.csv'
    protected.write_text('external sentinel\n', encoding='utf8')

    if linked_target == 'patient':
        link_parent = view_root / 'intraoperative'
        link_parent.mkdir(parents=True)
        link = link_parent / 'ref_synthetic.csv'
    else:
        view_root.mkdir(parents=True)
        link = view_root / f'{linked_target}.csv'
    _symlink_or_skip(link, protected)

    with pytest.raises(ValueError, match='symbolic link'):
        extract_parameters([source], output, config)

    assert protected.read_text(encoding='utf8') == 'external sentinel\n'
    assert not (view_root / 'preoperative' / 'ref_synthetic.csv').exists()


def _output_bytes(output):
    return {
        path.relative_to(output).as_posix(): path.read_bytes()
        for path in output.rglob('*') if path.is_file()
    }


@pytest.mark.parametrize('scenario, relative_path', [
    ('new', 'views/operations/operation_999/manual_analysis.txt'),
    ('new', 'views/operations/operation_001/intraoperative/manual_analysis.csv'),
    ('new', 'views/operations/operation_001/intraoperative/ref_synthetic.csv'),
    ('new', 'views/operations/operation_001/summary.csv'),
    ('new', 'views/operations/operation_001/operations.csv'),
    ('owned_extra', 'views/operations/operation_002/manual_analysis.txt'),
    ('owned_changed', 'views/operations/operation_001/intraoperative/ref_synthetic.csv'),
])
def test_unowned_view_artifacts_fail_before_any_output_changes(tmp_path, scenario, relative_path):
    first, second = two_operations(tmp_path)
    config = parameter_config(
        tmp_path / 'parameters.ini',
        'operation_mode = independent\npostoperative_mode = each',
    )
    output = tmp_path / 'extracted'
    if scenario != 'new':
        extract_parameters([first, second], output, config)
    else:
        canonical = output / 'preoperative/ref_synthetic.csv'
        canonical.parent.mkdir(parents=True)
        canonical.write_text('previous canonical output\n', encoding='utf8')
        (output / 'summary.csv').write_text('previous summary\n', encoding='utf8')
    protected = output / relative_path
    protected.parent.mkdir(parents=True, exist_ok=True)
    protected.write_text('manual analysis: preserve these bytes\n', encoding='utf8')
    before = _output_bytes(output)

    with pytest.raises(ValueError, match='[Oo]wnership|[Uu]nowned|[Rr]egenerat'):
        extract_parameters([first], output, config)

    assert _output_bytes(output) == before


def test_view_root_file_collision_fails_before_canonical_write(tmp_path):
    first, _ = two_operations(tmp_path)
    config = parameter_config(tmp_path / 'parameters.ini')
    output = tmp_path / 'extracted'
    output.mkdir()
    protected = output / 'views'
    protected.write_text('manual file at the view root\n', encoding='utf8')
    (output / 'summary.csv').write_text('previous canonical summary\n', encoding='utf8')
    before = _output_bytes(output)

    with pytest.raises(ValueError, match='[Oo]wnership|[Uu]nowned|[Rr]egenerat'):
        extract_parameters([first], output, config)

    assert _output_bytes(output) == before


@pytest.mark.parametrize('duplicate', ['schema_version', 'file'])
def test_duplicate_view_manifest_fields_fail_before_output_changes(tmp_path, duplicate):
    import json

    from src.preprocessing.parameters.view_ownership import MANIFEST_NAME

    first, _ = two_operations(tmp_path)
    config = parameter_config(tmp_path / 'parameters.ini')
    output = tmp_path / 'extracted'
    extract_parameters([first], output, config)
    manifest = output / 'views' / MANIFEST_NAME
    record = json.loads(manifest.read_text(encoding='utf8'))
    if duplicate == 'schema_version':
        content = json.dumps(record).replace('"schema_version": 1',
                                             '"schema_version": 1, "schema_version": 1')
    else:
        name, digest = next(iter(record['files'].items()))
        entry = json.dumps(name) + ': ' + json.dumps(digest)
        content = ('{"schema_version": 1, "files": '
                   + json.dumps(record['files'])[:-1] + ', ' + entry + '}}')
    manifest.write_text(content, encoding='utf8')
    before = _output_bytes(output)

    with pytest.raises(ValueError, match='[Oo]wnership|[Uu]nowned|[Rr]egenerat'):
        extract_parameters([first], output, config)

    assert _output_bytes(output) == before


def test_legacy_unmarked_views_require_explicit_regeneration(tmp_path):
    from src.preprocessing.parameters.view_ownership import MANIFEST_NAME

    first, _ = two_operations(tmp_path)
    config = parameter_config(tmp_path / 'parameters.ini')
    output = tmp_path / 'extracted'
    extract_parameters([first], output, config)
    (output / 'views' / MANIFEST_NAME).unlink()
    before = _output_bytes(output)

    with pytest.raises(ValueError, match='Move existing views aside.*new output directory'):
        extract_parameters([first], output, config)

    assert _output_bytes(output) == before


@pytest.mark.parametrize('bad_record', [
    'not-json',
    '{"schema_version": 2, "files": {}}',
    '{"schema_version": true, "files": {}}',
    '{"schema_version": 1, "files": []}',
    '{"schema_version": 1, "files": {"../summary.csv": "' + '0' * 64 + '"}}',
    '{"schema_version": 1, "files": {"combined/../../summary.csv": "' + '0' * 64 + '"}}',
    '{"schema_version": 1, "files": {"combined/summary.csv": "invalid-digest"}}',
])
def test_invalid_view_manifest_preserves_all_existing_outputs(tmp_path, bad_record):
    from src.preprocessing.parameters.view_ownership import MANIFEST_NAME

    first, _ = two_operations(tmp_path)
    config = parameter_config(tmp_path / 'parameters.ini')
    output = tmp_path / 'extracted'
    extract_parameters([first], output, config)
    (output / 'views' / MANIFEST_NAME).write_text(bad_record, encoding='utf8')
    before = _output_bytes(output)

    with pytest.raises(ValueError, match='[Oo]wnership|[Uu]nowned|[Rr]egenerat'):
        extract_parameters([first], output, config)

    assert _output_bytes(output) == before


@pytest.mark.parametrize('linked_target', ['stale_view', 'stale_child', 'active_phase', 'manifest'])
def test_owned_view_symlinks_fail_before_canonical_changes(tmp_path, linked_target):
    from src.preprocessing.parameters.view_ownership import MANIFEST_NAME

    first, second = two_operations(tmp_path)
    config = parameter_config(
        tmp_path / 'parameters.ini',
        'operation_mode = independent\npostoperative_mode = each',
    )
    output = tmp_path / 'extracted'
    extract_parameters([first, second], output, config)
    external = tmp_path / 'external'
    external.mkdir()
    protected = external / 'sentinel.csv'
    protected.write_text('external synthetic sentinel\n', encoding='utf8')
    operations = output / 'views/operations'
    if linked_target == 'stale_view':
        link = operations / 'operation_002'
        link.rename(tmp_path / 'prior_operation_002')
        _symlink_or_skip(link, external, target_is_directory=True)
    elif linked_target == 'active_phase':
        link = operations / 'operation_001/intraoperative'
        link.rename(tmp_path / 'prior_intraoperative')
        _symlink_or_skip(link, external, target_is_directory=True)
    else:
        link = (output / 'views' / MANIFEST_NAME if linked_target == 'manifest'
                else operations / 'operation_002/extra.csv')
        link.unlink(missing_ok=True)
        _symlink_or_skip(link, protected)
    before = _output_bytes(output)

    with pytest.raises(ValueError, match='symbolic link'):
        extract_parameters([first], output, config)

    assert link.is_symlink()
    assert protected.read_text(encoding='utf8') == 'external synthetic sentinel\n'
    assert _output_bytes(output) == before


@pytest.mark.parametrize('initial_mode', ['independent', 'combined'])
def test_owned_view_mode_change_reconciles_only_recorded_artifacts(tmp_path, initial_mode):
    import hashlib
    import json

    from src.preprocessing.parameters.view_ownership import MANIFEST_NAME

    sources = two_operations(tmp_path)
    output = tmp_path / 'extracted'
    config = parameter_config(
        tmp_path / 'parameters.ini',
        f'operation_mode = {initial_mode}\npostoperative_mode = each',
    )
    extract_parameters(sources, output, config)
    canonical_before = {
        name: content for name, content in _output_bytes(output).items()
        if not name.startswith('views/') and name != 'summary.csv'
    }
    final_mode = 'combined' if initial_mode == 'independent' else 'independent'
    parameter_config(config, f'operation_mode = {final_mode}\npostoperative_mode = each')

    extract_parameters(sources, output, config)

    views = output / 'views'
    assert not (views / ('operations' if initial_mode == 'independent' else 'combined')).exists()
    record = json.loads((views / MANIFEST_NAME).read_text(encoding='utf8'))
    generated = {
        path.relative_to(views).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in views.rglob('*.csv')
    }
    assert record == {'schema_version': 1, 'files': generated}
    assert table(output / 'summary.csv')[0]['operation_mode'] == final_mode
    assert {
        name: content for name, content in _output_bytes(output).items()
        if not name.startswith('views/') and name != 'summary.csv'
    } == canonical_before
