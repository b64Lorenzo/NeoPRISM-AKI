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


def setup_builder(root):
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
    (root / 'data/labels/aki_labels.csv').write_text(
        'patient_id,operation_id,aki_stage\np1,1,2\np1,2,0\np2,1,1\n', encoding='utf8'
    )

    canonical = root / 'results/parameters'
    (canonical / 'operations.csv').write_text(
        'patient_id,operation_id,operation_start_minutes,operation_end_minutes,postoperative_end_minutes\n'
        'p1,1,0,60,300\np1,2,300,360,500\np2,1,0,60,300\n',
        encoding='utf8',
    )
    (canonical / 'summary.csv').write_text(
        'patient_id,operation_count\np1,2\np2,1\n', encoding='utf8'
    )
    for patient, age in [('p1', 5), ('p2', 6)]:
        write_rows(canonical / 'preoperative' / f'{patient}.csv', [{
            'time_minutes': '', 'parameter_id': 'age', 'value': age,
            'unit': 'months', 'type': 'numeric', 'source_field': 'epic.age',
            'value_origin': 'observed', 'operation_id': '',
        }])

    for operation_id, patient_rows in {
        1: {'p1': (5, 10, 1.8), 'p2': (6, 11, 1.5)},
        2: {'p1': (5, 20, 1.0)},
    }.items():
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


def test_each_mode_unlabeled_rebuild_removes_stale_operation_label_sidecar(tmp_path):
    config = setup_builder(tmp_path)
    build(config)
    sidecar = config.output_dir / "operation_labels.csv"
    assert sidecar.is_file()

    report = build(config, require_labels=False)

    assert report["operation_labels_file"] is None
    assert not sidecar.exists()
    for path in report["input_files"]:
        assert Path(path).name == "patients_unlabeled.csv"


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
    assert {row['highest_observed_stage'] for row in sidecar} == {'2', '1'}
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


def test_aki_creatinine_cannot_be_a_postoperative_predictor_without_cutoff(tmp_path):
    setup_builder(tmp_path)
    path = tmp_path / 'config/inputsModel.ini'
    text = path.read_text(encoding='utf8').replace(
        'parameter_ids = preoperative/age, intraoperative/pulse',
        'parameter_ids = preoperative/age, intraoperative/pulse, postoperative/kreatinine',
    )
    path.write_text(text, encoding='utf8')

    with pytest.raises(ValueError, match='postoperative AKI creatinine cannot be a predictor'):
        load_config(path)