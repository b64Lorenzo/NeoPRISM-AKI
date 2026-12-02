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
    source = tmp_path / 'synthetic.csv'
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

    rows = table(output / 'unphased' / 'synthetic.csv')
    assert len(rows) == 1
    assert rows[0]['parameter_id'] == 'adm_deceased'
    assert rows[0]['source_field'] == 'q_umcg_aki_marco.adm_deceased'
    assert rows[0]['value'] == 'synthetic-value'


def two_operations(root):
    first = records(root / 'synthetic.csv', [
        [100, 'admission start', ''], [130, '', 10],
        [160, 'operation start', 20], [220, 'operation end', 30],
        [250, '', 31], [400, 'admission end', ''],
    ])
    second = records(root / 'synthetic_1.csv', [
        [400, 'admission end', ''], [340, 'operation end', 50],
        [280, 'operation start', 40], [100, 'admission start', ''],
    ])
    return first, second


def test_family_keeps_two_alternating_operations_and_postoperative_periods(tmp_path):
    sources = two_operations(tmp_path)
    output = tmp_path / 'extracted'
    result = extract_parameters(sources, output, parameter_config(tmp_path / 'parameters.ini'))
    def readings(phase):
        return [r for r in table(output / phase / 'synthetic.csv') if r['parameter_id'] == 'reading']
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
    valid = records(tmp_path / 'alpha.csv', [
        [100, 'admission start', ''], [160, 'operation start', 20],
        [220, 'operation end', 30], [400, 'admission end', ''],
    ])
    conflict = records(tmp_path / 'zeta.csv', [
        [100, 'admission start', ''], [101, 'admission start', ''],
        [160, 'operation start', 20], [220, 'operation end', 30],
    ])
    output = tmp_path / 'extracted'
    phase_output = output / 'preoperative' / 'alpha.csv'
    phase_output.parent.mkdir(parents=True)
    phase_output.write_text('stale family output\n', encoding='utf8')
    summary = output / 'summary.csv'
    summary.write_text('stale summary\n', encoding='utf8')

    with pytest.raises(ValueError, match='admission'):
        extract_parameters([valid, conflict], output, parameter_config(tmp_path / 'parameters.ini'))

    assert phase_output.read_text(encoding='utf8') == 'stale family output\n'
    assert summary.read_text(encoding='utf8') == 'stale summary\n'


def test_recognized_boundary_event_without_valid_timestamp_is_rejected(tmp_path):
    source = records(tmp_path / 'synthetic.csv', [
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
    source = records(tmp_path / 'synthetic.csv', [
        [100, 'admission start', ''], [160, 'operation start', 20],
        [220, 'operation end', 30],
    ])

    with pytest.raises(ValueError, match='multiple boundary roles'):
        extract_parameters([source], tmp_path / 'extracted', tmp_path / 'parameters.ini')


def test_independent_views_reuse_only_original_preop_and_select_one_operation(tmp_path):
    output = tmp_path / 'extracted'
    extract_parameters(
        two_operations(tmp_path),
        output,
        parameter_config(tmp_path / 'parameters.ini', 'operation_mode = independent\npostoperative_mode = each'),
    )

    def values(view, phase):
        return [r['value'] for r in table(view / phase / 'synthetic.csv') if r['parameter_id'] == 'reading']

    first = output / 'views' / 'operations' / 'operation_001'
    second = output / 'views' / 'operations' / 'operation_002'
    assert values(first, 'preoperative') == ['10']
    assert values(first, 'intraoperative') == ['20']
    assert values(first, 'postoperative') == ['30', '31']
    assert values(second, 'preoperative') == ['10']
    assert values(second, 'intraoperative') == ['40']
    assert values(second, 'postoperative') == ['50']
    first_summary = table(first / 'summary.csv')[0]
    assert first_summary['operation_count'] == '1'
    assert first_summary['original_operation_count'] == '2'
    assert first_summary['selected_operation_id'] == '1'


def test_combined_view_uses_operation_union_and_last_postoperative_period(tmp_path):
    output = tmp_path / 'extracted'
    extract_parameters(
        two_operations(tmp_path),
        output,
        parameter_config(tmp_path / 'parameters.ini', 'operation_mode = combined\npostoperative_mode = last'),
    )

    view = output / 'views' / 'combined'
    assert [r['value'] for r in table(view / 'intraoperative/synthetic.csv') if r['parameter_id'] == 'reading'] == ['20', '40']
    assert [r['value'] for r in table(view / 'postoperative/synthetic.csv') if r['parameter_id'] == 'reading'] == ['50']
    assert [r['operation_id'] for r in table(view / 'intraoperative/synthetic.csv') if r['parameter_id'] == 'reading'] == ['1', '2']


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

    rows = table(output / 'intraoperative/synthetic.csv')
    duration = next(row for row in rows if row['parameter_id'] == 'operation_duration')
    assert duration['value'] == '2'
    assert duration['operation_id'] == ''
    combined_rows = table(output / 'views/combined/intraoperative/synthetic.csv')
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
            / 'intraoperative/synthetic.csv'
        )
        duration = next(
            row for row in operation_rows if row['parameter_id'] == 'operation_duration'
        )
        assert duration['value'] == '1'
        assert duration['operation_id'] == str(operation_id)


@pytest.mark.parametrize('mode, selected_stage', [
    ('last', 0),
    ('each', None),
    ('combined', 2),
])
def test_extracted_operation_ids_drive_separate_aki_windows(tmp_path, mode, selected_stage):
    source = records(tmp_path / 'synthetic.csv', [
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

    result = derive_labels(
        output,
        ['synthetic'],
        ClinicalLabelConfig(creatinine_unit='mg/dL', postoperative_mode=mode),
    )['synthetic']

    assert [result['operations'][operation_id]['stage'] for operation_id in (1, 2)] == [2, 0]
    assert result['stage'] == selected_stage
    assert result['operation_count'] == 2
