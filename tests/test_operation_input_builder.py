import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.preprocessing.inputsModel.builder import build
from src.preprocessing.inputsModel.config import load_config
from src.preprocessing.inputsModel.run import run as run_inputs_model

FIELDS = [
    'time_minutes', 'parameter_id', 'value', 'unit', 'type',
    'source_field', 'value_origin', 'operation_id',
]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def setup_builder(root, patient_count=2):
    (root / 'config').mkdir()
    (root / 'results/parameters').mkdir(parents=True)
    (root / 'data/labels').mkdir(parents=True)
    (root / 'config/parameters.ini').write_text('''[settings]
operation_mode = independent
postoperative_mode = each
[timestamps]
fields = timestamp
[boundary.operation_start]
fields = event
phrases = incision
[boundary.operation_end]
fields = event
phrases = closure
[parameter.age]
phase = preoperative
source_fields = epic.age
type = numeric
unit = months
timed = false
[parameter.pulse]
phase = intraoperative
source_fields = epic.pulse
type = numeric
unit = bpm
[parameter.kreatinine]
phase = postoperative
source_fields = epic.creatinine
type = numeric
unit = mg/dL
''', encoding='utf8')
    (root / 'config/inputsModel.ini').write_text('''[paths]
input_directory = results/parameters
parameter_config = config/parameters.ini
labels_csv = data/labels/aki_labels.csv
output_directory = results/inputsModel
[features]
parameter_ids = preoperative/age, intraoperative/pulse
aggregation = patient_mean
[labels]
kind = kdigo_stage
column = aki_stage
source = external
postoperative_mode = each
''', encoding='utf8')
    patients = [(f'p{i}', i + 4) for i in range(1, patient_count + 1)]
    stages = {'p1': 2, 'p2': 1, 'p3': 0, 'p4': 1, 'p5': 0}
    label_rows = ['patient_id,operation_id,aki_stage\n']
    label_rows.extend(f'{patient},1,{stages[patient]}\n' for patient, _ in patients)
    label_rows.append('p1,2,0\n')
    (root / 'data/labels/aki_labels.csv').write_text(''.join(label_rows), encoding='utf8')

    canonical = root / 'results/parameters'
    (canonical / 'operations.csv').write_text(
        'patient_id,operation_id,operation_start_minutes,operation_end_minutes,postoperative_end_minutes\n'
        + ''.join(f'{patient},1,0,60,300\n' for patient, _ in patients)
        + 'p1,2,300,360,500\n',
        encoding='utf8',
    )
    (canonical / 'summary.csv').write_text(
        'patient_id,operation_count\n'
        + ''.join(f'{patient},{2 if patient == "p1" else 1}\n' for patient, _ in patients),
        encoding='utf8',
    )
    for patient, age in patients:
        write_rows(canonical / 'preoperative' / f'{patient}.csv', [{
            'time_minutes': '', 'parameter_id': 'age', 'value': age,
            'unit': 'months', 'type': 'numeric', 'source_field': 'epic.age',
            'value_origin': 'observed', 'operation_id': '',
        }])

    operation_patient_rows = {
        1: {
            patient: (
                age,
                10 + index,
                1.8 if patient == 'p1' else 1.5 if patient == 'p2' else 1.2,
            )
            for index, (patient, age) in enumerate(patients)
        },
        2: {'p1': (5, 20, 1.0)},
    }
    for operation_id, patient_rows in operation_patient_rows.items():
        view = canonical / 'views/operations' / f'operation_{operation_id:03d}'
        for patient, (age, pulse, creatinine) in patient_rows.items():
            write_rows(view / 'preoperative' / f'{patient}.csv', [{
                'time_minutes': '', 'parameter_id': 'age', 'value': age,
                'unit': 'months', 'type': 'numeric', 'source_field': 'epic.age',
                'value_origin': 'observed', 'operation_id': '',
            }])
            write_rows(view / 'intraoperative' / f'{patient}.csv', [{
                'time_minutes': '10', 'parameter_id': 'pulse', 'value': pulse,
                'unit': 'bpm', 'type': 'numeric', 'source_field': 'epic.pulse',
                'value_origin': 'observed', 'operation_id': operation_id,
            }])
            write_rows(view / 'postoperative' / f'{patient}.csv', [{
                'time_minutes': '90', 'parameter_id': 'kreatinine', 'value': creatinine,
                'unit': 'mg/dL', 'type': 'numeric', 'source_field': 'epic.creatinine',
                'value_origin': 'observed', 'operation_id': operation_id,
            }])
        (view / 'operations.csv').write_text(
            'patient_id,operation_id,operation_start_minutes,operation_end_minutes,postoperative_end_minutes\n'
            + ''.join(f'{patient},{operation_id},0,60,300\n' for patient in patient_rows),
            encoding='utf8',
        )
        (view / 'summary.csv').write_text(
            'patient_id,operation_count,original_operation_count,selected_operation_id\n'
            + ''.join(f'{patient},1,{2 if patient == "p1" else 1},{operation_id}\n'
                      for patient in patient_rows),
            encoding='utf8',
        )
    return load_config(root / 'config/inputsModel.ini')


def test_each_mode_writes_separate_patient_tables_and_operation_label_sidecar(tmp_path):
    config = setup_builder(tmp_path)
    report = build(config)

    assert config.label_settings is not None
    assert config.label_settings.clinical.postoperative_mode == 'each'
    assert not (config.output_dir / 'patients_labeled.csv').exists()
    assert len(report['input_files']) == 2
    tables = {}
    for path in report['input_files']:
        table_path = Path(path)
        with table_path.open(newline='', encoding='utf8') as stream:
            tables[int(table_path.parent.name.removeprefix('operation_'))] = list(
                csv.DictReader(stream)
            )
    assert [row['patient_id'] for row in tables[1]] == ['p1', 'p2']
    assert [row['patient_id'] for row in tables[2]] == ['p1']
    assert tables[1][0]['intraoperative/pulse'] == '10'
    assert tables[2][0]['intraoperative/pulse'] == '20'
    assert tables[1][0]['aki_stage'] == '2'
    assert tables[2][0]['aki_stage'] == '0'
    sidecar = list(csv.DictReader((config.output_dir / 'operation_labels.csv').open(newline='', encoding='utf8')))
    assert [(row['patient_id'], row['operation_id'], row['aki_stage']) for row in sidecar] == [
        ('p1', '1', '2'), ('p2', '1', '1'), ('p1', '2', '0'),
    ]
    summary = json.loads((config.output_dir / 'summary.json').read_text(encoding='utf8'))
    assert summary['operation_tables']['1']['patients'] == 2
    assert summary['operation_tables']['2']['patients'] == 1


def test_first_mode_uses_operation_one_features_labels_and_no_operation_exclusion(tmp_path):
    from dataclasses import replace

    config = setup_builder(tmp_path, patient_count=2)
    parameter_ini = tmp_path / 'config/parameters.ini'
    parameter_ini.write_text(
        parameter_ini.read_text(encoding='utf8').replace(
            'postoperative_mode = each', 'postoperative_mode = first'
        ),
        encoding='utf8',
    )
    input_ini = tmp_path / 'config/inputsModel.ini'
    input_ini.write_text(
        input_ini.read_text(encoding='utf8').replace(
            'postoperative_mode = each', 'postoperative_mode = first'
        ),
        encoding='utf8',
    )
    config = load_config(input_ini)

    canonical = tmp_path / 'results/parameters'
    (canonical / 'summary.csv').write_text(
        (canonical / 'summary.csv').read_text(encoding='utf8') + 'p3,0\n',
        encoding='utf8',
    )
    first_summary = canonical / 'views/operations/operation_001/summary.csv'
    with first_summary.open(newline='', encoding='utf8') as stream:
        view_rows = list(csv.DictReader(stream))
    view_fields = [
        'patient_id', 'operation_count', 'original_operation_count', 'selected_operation_id',
        'operation_mode', 'postoperative_mode',
    ]
    with first_summary.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=view_fields)
        writer.writeheader()
        for view_row in view_rows:
            view_row.update(operation_mode='independent', postoperative_mode='first')
            writer.writerow(view_row)
    for patient, age in (('p1', 4), ('p2', 5)):
        write_rows(canonical / 'views/operations/operation_001/preoperative' / f'{patient}.csv', [{
            'time_minutes': '', 'parameter_id': 'age', 'value': age, 'unit': 'months',
            'type': 'numeric', 'source_field': 'epic.age', 'value_origin': 'observed', 'operation_id': '',
        }])
    write_rows(canonical / 'preoperative/p1.csv', [
        {'time_minutes': '', 'parameter_id': 'age', 'value': 4, 'unit': 'months',
         'type': 'numeric', 'source_field': 'epic.age', 'value_origin': 'observed', 'operation_id': ''},
        {'time_minutes': '', 'parameter_id': 'age', 'value': 5, 'unit': 'months',
         'type': 'numeric', 'source_field': 'epic.age', 'value_origin': 'observed', 'operation_id': ''},
    ])
    write_rows(canonical / 'intraoperative/p1.csv', [
        {'time_minutes': '10', 'parameter_id': 'pulse', 'value': 10, 'unit': 'bpm',
         'type': 'numeric', 'source_field': 'epic.pulse', 'value_origin': 'observed', 'operation_id': 1},
        {'time_minutes': '310', 'parameter_id': 'pulse', 'value': 20, 'unit': 'bpm',
         'type': 'numeric', 'source_field': 'epic.pulse', 'value_origin': 'observed', 'operation_id': 2},
    ])
    write_rows(canonical / 'preoperative/p3.csv', [{
        'time_minutes': '', 'parameter_id': 'age', 'value': 99, 'unit': 'months',
        'type': 'numeric', 'source_field': 'epic.age', 'value_origin': 'observed', 'operation_id': '',
    }])
    write_rows(canonical / 'intraoperative/p3.csv', [{
        'time_minutes': '10', 'parameter_id': 'pulse', 'value': 999, 'unit': 'bpm',
        'type': 'numeric', 'source_field': 'epic.pulse', 'value_origin': 'observed', 'operation_id': '',
    }])

    report = build(config)
    with (config.output_dir / 'patients_labeled.csv').open(newline='', encoding='utf8') as stream:
        labeled = list(csv.DictReader(stream))

    assert report['patients'] == 2
    assert [(row['patient_id'], row['preoperative/age'], row['intraoperative/pulse'])
            for row in labeled] == [('p1', '4', '10'), ('p2', '5', '11')]
    assert [row['aki_stage'] for row in labeled] == ['2', '1']
    assert labeled[0]['selected_operation_id'] == '1'
    assert labeled[0]['selected_for_analysis'] == 'True'
    assert labeled[0]['assessment'] == 'not_applicable'
    assert labeled[0]['assessment_provenance'] == 'external_adjudication'
    from src.models.data import read_matrix
    _matrix_rows, implicit_features = read_matrix(
        config.output_dir / 'patients_labeled.csv', target_column='aki_stage'
    )
    assert implicit_features == ['preoperative/age', 'intraoperative/pulse']
    sidecar = list(csv.DictReader((config.output_dir / 'operation_labels.csv').open(
        newline='', encoding='utf8')))
    assert [(row['patient_id'], row['operation_id']) for row in sidecar] == [
        ('p1', '1'), ('p1', '2'), ('p2', '1'),
    ]
    assert [(row['operation_id'], row['selected_for_analysis']) for row in sidecar[:2]] == [
        ('1', 'True'), ('2', 'False'),
    ]
    summary = json.loads((config.output_dir / 'summary.json').read_text(encoding='utf8'))
    assert summary['assessment'] == 'not_applicable'
    assert summary['assessment_provenance'] == 'external_adjudication'

    unlabeled_config = replace(config, output_dir=tmp_path / 'results/inputsModel_first_unlabeled')
    build(unlabeled_config, require_labels=False)
    with (unlabeled_config.output_dir / 'patients_unlabeled.csv').open(
        newline='', encoding='utf8'
    ) as stream:
        unlabeled = list(csv.DictReader(stream))
    assert [(row['patient_id'], row['preoperative/age'], row['intraoperative/pulse'])
            for row in unlabeled] == [('p1', '4', '10'), ('p2', '5', '11')]


def test_first_mode_rejects_mismatched_extraction_configuration(tmp_path):
    setup_builder(tmp_path)
    input_ini = tmp_path / 'config/inputsModel.ini'
    input_ini.write_text(
        input_ini.read_text(encoding='utf8').replace(
            'postoperative_mode = each', 'postoperative_mode = first'
        ),
        encoding='utf8',
    )
    config = load_config(input_ini)

    with pytest.raises(ValueError, match='parameter extraction configured'):
        build(config)


@pytest.mark.parametrize('postoperative_mode', ['each', 'combined'])
@pytest.mark.parametrize('patient_count', [1, 2, 3, 4])
def test_small_cohort_summary_reports_exact_counts(
    tmp_path, postoperative_mode, patient_count
):
    config = setup_builder(tmp_path, patient_count=patient_count)
    if postoperative_mode == 'combined':
        config_path = tmp_path / 'config/inputsModel.ini'
        config_path.write_text(
            config_path.read_text(encoding='utf8').replace(
                'postoperative_mode = each', 'postoperative_mode = combined'
            ),
            encoding='utf8',
        )
        config = load_config(config_path)

    report = build(config)
    summary = json.loads((config.output_dir / 'summary.json').read_text(encoding='utf8'))
    expected_patients = patient_count + 1 if postoperative_mode == 'each' else patient_count
    target_count = ('labeled_no_aki', 'labeled_aki', 'unlabeled_patients')
    expected_missing = {feature: 0 for feature in config.features}
    if postoperative_mode == 'combined':
        expected_missing['intraoperative/pulse'] = patient_count
    for output in (report, summary):
        assert output['patients'] == expected_patients
        assert output['missing_by_feature'] == expected_missing
        assert all(isinstance(output[field], int) for field in target_count)
        assert sum(output[field] for field in target_count) == expected_patients
        if postoperative_mode == 'each':
            assert output['unique_patients'] == patient_count
            assert all(
                table['patients'] == (patient_count if operation_id == '1' else 1)
                and sum(table[field] for field in target_count) == table['patients']
                for operation_id, table in output['operation_tables'].items()
            )



def test_summary_reports_exact_counts_at_five_patients(tmp_path):
    config = setup_builder(tmp_path, patient_count=5)
    config_path = tmp_path / 'config/inputsModel.ini'
    config_path.write_text(
        config_path.read_text(encoding='utf8').replace(
            'postoperative_mode = each', 'postoperative_mode = combined'
        ),
        encoding='utf8',
    )
    config = load_config(config_path)

    report = build(config)

    assert report['patients'] == 5
    assert report['labeled_no_aki'] == 2
    assert report['labeled_aki'] == 3
    assert report['unlabeled_patients'] == 0
    assert report['missing_by_feature'] == {
        'preoperative/age': 0,
        'intraoperative/pulse': 5,
    }


def test_each_mode_reports_exact_group_and_union_counts_with_overlap(tmp_path):
    config = setup_builder(tmp_path, patient_count=5)
    extra_patients = ['p6', 'p7', 'p8', 'p9']
    ages = {patient: 10 + index for index, patient in enumerate(extra_patients)}

    label_file = tmp_path / 'data/labels/aki_labels.csv'
    with label_file.open('a', encoding='utf8') as stream:
        stream.writelines(f'{patient},2,{index % 2}\n'
                          for index, patient in enumerate(extra_patients))

    base = tmp_path / 'results/parameters'
    with (base / 'operations.csv').open('a', encoding='utf8') as stream:
        stream.writelines(f'{patient},2,300,360,500\n' for patient in extra_patients)
    with (base / 'summary.csv').open('a', encoding='utf8') as stream:
        stream.writelines(f'{patient},1\n' for patient in extra_patients)
    for patient, age in ages.items():
        write_rows(base / 'preoperative' / f'{patient}.csv', [{
            'time_minutes': '', 'parameter_id': 'age', 'value': age,
            'unit': 'months', 'type': 'numeric', 'source_field': 'epic.age',
            'value_origin': 'observed', 'operation_id': '',
        }])

    view = base / 'views/operations/operation_002'
    for index, (patient, age) in enumerate(ages.items()):
        for phase, parameter, value, unit, time in (
            ('preoperative', 'age', age, 'months', ''),
            ('intraoperative', 'pulse', 30 + index, 'bpm', '310'),
            ('postoperative', 'kreatinine', 1.2, 'mg/dL', '390'),
        ):
            write_rows(view / phase / f'{patient}.csv', [{
                'time_minutes': time, 'parameter_id': parameter, 'value': value,
                'unit': unit, 'type': 'numeric',
                'source_field': f'epic.{parameter}', 'value_origin': 'observed',
                'operation_id': '' if phase == 'preoperative' else 2,
            }])
    with (view / 'operations.csv').open('a', encoding='utf8') as stream:
        stream.writelines(f'{patient},2,300,360,500\n' for patient in extra_patients)
    with (view / 'summary.csv').open('a', encoding='utf8') as stream:
        stream.writelines(f'{patient},1,2,2\n' for patient in extra_patients)

    report = build(config)
    summary = json.loads((config.output_dir / 'summary.json').read_text(encoding='utf8'))

    # Exact operation and union counts are intentionally reported, even for small groups.
    for output in (report, summary):
        assert output['patients'] == 10
        assert output['unique_patients'] == 9
        assert output['missing_by_feature'] == {feature: 0 for feature in config.features}
        assert output['labeled_no_aki'] == 5
        assert output['labeled_aki'] == 5
        assert output['unlabeled_patients'] == 0
        assert output['operation_tables']['1']['patients'] == 5
        assert output['operation_tables']['1']['labeled_no_aki'] == 2
        assert output['operation_tables']['1']['labeled_aki'] == 3
        assert output['operation_tables']['2']['patients'] == 5
        assert output['operation_tables']['2']['labeled_no_aki'] == 3
        assert output['operation_tables']['2']['labeled_aki'] == 2


def test_each_mode_cutoff_is_relative_to_operation_start(tmp_path):
    config = setup_builder(tmp_path)
    config_path = tmp_path / 'config/inputsModel.ini'
    config_path.write_text(
        config_path.read_text(encoding='utf8').replace(
            'aggregation = patient_mean',
            'aggregation = patient_mean\ncutoff_minutes = 60',
        ),
        encoding='utf8',
    )
    config = load_config(config_path)

    second_view = config.extracted_dir / 'views/operations/operation_002'
    write_rows(second_view / 'intraoperative/p1.csv', [
        {
            'time_minutes': '350', 'parameter_id': 'pulse', 'value': '20',
            'unit': 'bpm', 'type': 'numeric', 'source_field': 'epic.pulse',
            'value_origin': 'observed', 'operation_id': '2',
        },
        {
            'time_minutes': '361', 'parameter_id': 'pulse', 'value': '22',
            'unit': 'bpm', 'type': 'numeric', 'source_field': 'epic.pulse',
            'value_origin': 'observed', 'operation_id': '2',
        },
    ])
    (second_view / 'operations.csv').write_text(
        'patient_id,operation_id,operation_start_minutes,operation_end_minutes,postoperative_end_minutes\n'
        'p1,2,300,360,500\n',
        encoding='utf8',
    )

    report = build(config)

    with Path(report['input_files'][1]).open(newline='', encoding='utf8') as input_file:
        table = list(csv.DictReader(input_file))
    assert table[0]['intraoperative/pulse'] == '20'


def test_each_mode_unlabeled_rebuild_removes_sidecar_after_labeled_tables_are_removed(tmp_path):
    config = setup_builder(tmp_path)
    build(config)
    sidecar = config.output_dir / "operation_labels.csv"
    assert sidecar.is_file()
    for labeled_table in (config.output_dir / 'operations').glob(
        'operation_*/patients_labeled.csv'
    ):
        labeled_table.unlink()

    report = build(config, require_labels=False)

    assert report["operation_labels_file"] is None
    assert not sidecar.exists()
    for path in report["input_files"]:
        assert Path(path).name == "patients_unlabeled.csv"
    summary = json.loads((config.output_dir / 'summary.json').read_text(encoding='utf8'))
    for output in (report, summary):
        assert output['patients'] == 3
        assert output['unique_patients'] == 2
        assert output['missing_by_feature'] == {feature: 0 for feature in config.features}


def test_patient_level_mode_writes_operation_outcome_sidecar(tmp_path):
    setup_builder(tmp_path)
    path = tmp_path / 'config/inputsModel.ini'
    path.write_text(
        path.read_text(encoding='utf8').replace(
            'postoperative_mode = each', 'postoperative_mode = combined'
        ),
        encoding='utf8',
    )
    config = load_config(path)

    report = build(config)

    assert report['postoperative_mode'] == 'combined'
    with (config.output_dir / 'patients_labeled.csv').open(newline='', encoding='utf8') as stream:
        patients = list(csv.DictReader(stream))
    assert [(row['patient_id'], row['aki_stage']) for row in patients] == [
        ('p1', '2'), ('p2', '1'),
    ]
    with (config.output_dir / 'operation_labels.csv').open(newline='', encoding='utf8') as stream:
        sidecar = list(csv.DictReader(stream))
    assert [(row['patient_id'], row['operation_id'], row['aki_stage']) for row in sidecar] == [
        ('p1', '1', '2'), ('p1', '2', '0'), ('p2', '1', '1'),
    ]
    assert {row['postoperative_mode'] for row in sidecar} == {'combined'}
    assert [(row['patient_id'], row['operation_id'], row['highest_observed_stage'])
            for row in sidecar] == [
        ('p1', '1', ''), ('p1', '2', ''), ('p2', '1', ''),
    ]
    assert {row['label_source'] for row in sidecar} == {'external'}


def test_patient_level_cli_reports_operation_sidecar(tmp_path, capsys):
    setup_builder(tmp_path)
    path = tmp_path / 'config/inputsModel.ini'
    path.write_text(
        path.read_text(encoding='utf8').replace(
            'postoperative_mode = each', 'postoperative_mode = combined'
        ),
        encoding='utf8',
    )

    assert run_inputs_model(SimpleNamespace(config=path, unlabeled=False)) == 0

    assert str(tmp_path / 'results/inputsModel/operation_labels.csv') in capsys.readouterr().out


def test_each_mode_requires_independent_extraction_views(tmp_path):
    config = setup_builder(tmp_path)
    config.parameters_ini.write_text(
        config.parameters_ini.read_text(encoding='utf8').replace(
            'operation_mode = independent', 'operation_mode = combined'
        ),
        encoding='utf8',
    )
    with pytest.raises(ValueError, match='operation_mode = independent'):
        build(config)


def test_each_mode_requires_matching_extraction_postoperative_selection(tmp_path):
    config = setup_builder(tmp_path)
    config.parameters_ini.write_text(
        config.parameters_ini.read_text(encoding='utf8').replace(
            'postoperative_mode = each', 'postoperative_mode = last'
        ),
        encoding='utf8',
    )
    with pytest.raises(ValueError, match='extraction postoperative_mode = each'):
        build(config)


def test_each_mode_refuses_stale_pooled_patient_matrix(tmp_path):
    config = setup_builder(tmp_path)
    config.output_dir.mkdir(parents=True)
    stale = config.output_dir / 'patients_labeled.csv'
    stale.write_text('leave me unchanged\n', encoding='utf8')

    with pytest.raises(ValueError, match='pooled patient-level matrix'):
        build(config)

    assert stale.read_text(encoding='utf8') == 'leave me unchanged\n'
    assert not list(config.output_dir.glob('operation_*/patients_labeled.csv'))


def test_each_mode_refuses_unlabeled_rebuild_with_stale_labeled_tables(tmp_path):
    config = setup_builder(tmp_path)
    build(config)
    stale_tables = sorted(
        (config.output_dir / 'operations').glob('operation_*/patients_labeled.csv')
    )
    sidecar = config.output_dir / 'operation_labels.csv'
    sidecar_before = sidecar.read_bytes()
    assert stale_tables

    with pytest.raises(ValueError, match='Stale patient-level'):
        build(config, require_labels=False)

    assert all(path.is_file() for path in stale_tables)
    assert sidecar.read_bytes() == sidecar_before
    assert not list(
        (config.output_dir / 'operations').glob('operation_*/patients_unlabeled.csv')
    )


def test_pooled_mode_refuses_stale_operation_patient_tables(tmp_path):
    config = setup_builder(tmp_path)
    build(config)
    path = tmp_path / 'config/inputsModel.ini'
    path.write_text(
        path.read_text(encoding='utf8').replace(
            'postoperative_mode = each', 'postoperative_mode = combined'
        ),
        encoding='utf8',
    )
    config = load_config(path)
    stale_tables = sorted(
        (config.output_dir / 'operations').glob('operation_*/patients_labeled.csv')
    )
    before = {table: table.read_bytes() for table in stale_tables}

    with pytest.raises(ValueError, match='Stale patient-level'):
        build(config)

    assert not (config.output_dir / 'patients_labeled.csv').exists()
    assert {table: table.read_bytes() for table in stale_tables} == before


def test_pooled_mode_refuses_unlabeled_rebuild_with_stale_labeled_matrix(tmp_path):
    setup_builder(tmp_path)
    path = tmp_path / 'config/inputsModel.ini'
    path.write_text(
        path.read_text(encoding='utf8').replace(
            'postoperative_mode = each', 'postoperative_mode = combined'
        ),
        encoding='utf8',
    )
    config = load_config(path)
    build(config)
    stale = config.output_dir / 'patients_labeled.csv'
    before = stale.read_bytes()

    with pytest.raises(ValueError, match='Stale patient-level'):
        build(config, require_labels=False)

    assert stale.read_bytes() == before
    assert not (config.output_dir / 'patients_unlabeled.csv').exists()


def test_aki_creatinine_cannot_be_a_postoperative_predictor_without_cutoff(tmp_path):
    setup_builder(tmp_path)
    path = tmp_path / 'config/inputsModel.ini'
    text = path.read_text(encoding='utf8').replace(
        '[labels]', '[clinical_aki]\ncreatinine_parameter_id = kreatinine\n[labels]',
    ).replace(
        'parameter_ids = preoperative/age, intraoperative/pulse',
        'parameter_ids = preoperative/age, intraoperative/pulse, postoperative/kreatinine',
    )
    path.write_text(text, encoding='utf8')

    with pytest.raises(ValueError, match='postoperative AKI creatinine cannot be a predictor'):
        load_config(path)