"""Synthetic end-to-end XML/CLI coverage for operation-aware exports."""

import csv
import os
import subprocess
import sys
from pathlib import Path


def run_pipeline(root: Path, config: Path) -> str:
    environment = dict(os.environ)
    environment['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])
    completed = subprocess.run(
        [sys.executable, '-m', 'src.cli', 'pipeline', '--config', str(config)],
        cwd=root,
        check=False,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return completed.stdout


def write_source(path: Path, *, operations: int, age: int, pulse_base: int) -> None:
    rows = [['2026-01-01T07:00:00', '', str(age), '', '']]
    for index in range(operations):
        start_hour = 8 + index * 2
        rows.extend([
            [f'2026-01-01T{start_hour:02d}:00:00', 'operation start', '', str(pulse_base + index), ''],
            [f'2026-01-01T{start_hour:02d}:30:00', 'operation end', '', str(pulse_base + index + 1), ''],
            [f'2026-01-01T{start_hour:02d}:45:00', '', '', '', str(0.6 + index * 0.2)],
        ])
    with path.open('w', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['timestamp', 'event', 'age', 'pulse', 'creatinine'])
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline='', encoding='utf8') as stream:
        return list(csv.DictReader(stream))


def test_synthetic_xml_extracts_multiple_operations_and_builds_isolated_matrices(tmp_path):
    config_dir = tmp_path / 'config'
    raw_dir = tmp_path / 'raw'
    labels_dir = tmp_path / 'data/labels'
    config_dir.mkdir()
    raw_dir.mkdir()
    labels_dir.mkdir(parents=True)
    write_source(raw_dir / 'ref_p1.csv', operations=2, age=4, pulse_base=100)
    write_source(raw_dir / 'ref_p2.csv', operations=1, age=6, pulse_base=110)

    (config_dir / 'parameters.ini').write_text('''[settings]
missing_tokens = NA
operation_mode = independent
postoperative_mode = each
admission_consistency = if_present
[timestamps]
fields = timestamp
[boundary.operation_start]
fields = event
phrases = operation start
[boundary.operation_end]
fields = event
phrases = operation end
[parameter.age]
phase = preoperative
source_fields = age
type = numeric
unit = months
timed = false
[parameter.pulse]
phase = intraoperative
source_fields = pulse
type = numeric
unit = bpm
[parameter.kreatinine]
phase = postoperative
source_fields = creatinine
type = numeric
unit = mg/dL
''', encoding='utf8')
    (config_dir / 'inputs.ini').write_text('''[paths]
input_directory = extracted
parameter_config = config/parameters.ini
labels_csv = data/labels/operation_aki_labels.csv
output_directory = matrices
[features]
parameter_ids = preoperative/age, intraoperative/pulse
aggregation = patient_mean
[labels]
source = external
kind = kdigo_stage
column = aki_stage
postoperative_mode = each
''', encoding='utf8')
    (labels_dir / 'operation_aki_labels.csv').write_text(
        'patient_id,operation_id,aki_stage\nref_p1,1,2\nref_p1,2,0\nref_p2,1,1\n', encoding='utf8'
    )
    pipeline = config_dir / 'pipeline.xml'
    pipeline.write_text('''<pipelineConfiguration>
<preprocessing>
<extraction run="true" config="parameters.ini" outputDir="../extracted"><input>../raw</input></extraction>
<inputsModel run="true" config="inputs.ini" unlabeled="false"/>
</preprocessing>
</pipelineConfiguration>''', encoding='utf8')

    output = run_pipeline(tmp_path, pipeline)

    assert 'patient-operation rows across 2 tables' in output
    operations = read_csv(tmp_path / 'extracted/operations.csv')
    assert [(row['patient_id'], row['operation_id']) for row in operations] == [
        ('ref_p1', '1'), ('ref_p1', '2'), ('ref_p2', '1'),
    ]
    first = read_csv(tmp_path / 'matrices/operations/operation_001/patients_labeled.csv')
    second = read_csv(tmp_path / 'matrices/operations/operation_002/patients_labeled.csv')
    assert [row['patient_id'] for row in first] == ['ref_p1', 'ref_p2']
    assert [row['patient_id'] for row in second] == ['ref_p1']
    assert first[0]['preoperative/age'] == '4'
    assert second[0]['preoperative/age'] == ''
    assert first[0]['aki_stage'] == '2'
    assert second[0]['aki_stage'] == '0'
    assert not (tmp_path / 'matrices/patients_labeled.csv').exists()
    sidecar = read_csv(tmp_path / 'matrices/operation_labels.csv')
    assert [(row['patient_id'], row['operation_id'], row['aki_stage']) for row in sidecar] == [
        ('ref_p1', '1', '2'), ('ref_p2', '1', '1'), ('ref_p1', '2', '0'),
    ]