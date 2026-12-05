"""Configuration, reviewed evidence and real synthetic CSV-building contracts."""

import csv

import pytest
from test_operation_input_builder import setup_builder

from src.preprocessing.inputsModel.config import load_config


def read_rows(path):
    """Read a synthetic CSV table while closing its file handle."""
    with open(path, newline='', encoding='utf8') as stream:
        return list(csv.DictReader(stream))


def clinical_section(**overrides):
    settings = {'creatinine_parameter_id': 'kreatinine', 'creatinine_unit': 'mg/dL',
                'baseline_strategy': 'preoperative_last', 'window_hours': '72',
                'threshold_profile': 'neonatal_2017'}
    settings.update(overrides)
    return '\n[clinical_aki]\n' + '\n'.join(f'{key} = {value}' for key, value in settings.items()) + '\n'


def test_external_only_configuration_contains_no_unused_clinical_defaults(tmp_path):
    config = setup_builder(tmp_path)

    clinical = config.label_settings.clinical
    assert clinical.creatinine_parameter_id is None
    assert clinical.creatinine_unit is None
    assert clinical.window_hours is None
    assert clinical.baseline_strategy is None
    assert clinical.threshold_profile is None
    assert config.label_settings.outcomes.mortality_window_hours is None


@pytest.mark.parametrize('source', ['creatinine', 'external_override', 'consensus'])
@pytest.mark.parametrize('missing', ['creatinine_parameter_id', 'creatinine_unit',
                                    'baseline_strategy', 'window_hours', 'threshold_profile'])
def test_enabled_clinical_derivation_requires_every_protocol_choice(tmp_path, source, missing):
    setup_builder(tmp_path)
    path = tmp_path / 'config/inputsModel.ini'
    text = path.read_text(encoding='utf8').replace('source = external', f'source = {source}')
    path.write_text(text + clinical_section(**{missing: ''}), encoding='utf8')

    with pytest.raises(ValueError, match=missing):
        load_config(path)


@pytest.mark.parametrize('horizon', ['', '0', '-1', 'nan', 'inf'])
def test_requested_mortality_has_no_implicit_or_nonfinite_horizon(tmp_path, horizon):
    setup_builder(tmp_path)
    path = tmp_path / 'config/inputsModel.ini'
    path.write_text(path.read_text(encoding='utf8') +
                    f'\n[outcomes]\nmortality_window_hours = {horizon}\n', encoding='utf8')
    with pytest.raises(ValueError, match='mortality_window_hours'):
        load_config(path)


def evidence_file(path, rows):
    from src.preprocessing.inputsModel.outcomes import EVIDENCE_COLUMNS

    with path.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=EVIDENCE_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({'patient_id': 'p1', 'operation_id': '1',
                             'termination': 'unknown', 'provenance': 'synthetic review', **row})


def test_reviewed_evidence_loader_uses_exact_episode_keys_and_unknown_absent_rows(tmp_path):
    from src.preprocessing.inputsModel.outcomes import load_episode_evidence
    from src.preprocessing.operation_metadata import OperationWindow

    path = tmp_path / 'evidence.csv'
    evidence_file(path, [{'termination': 'live', 'renal_followup_end_minutes': '120',
                          'renal_negative_adequate': 'true', 'renal_maximum_ascertained': 'false'}])
    windows = {'p1': (OperationWindow(1, 0, 60, None), OperationWindow(2, 300, 360, None))}
    evidence = load_episode_evidence(path, windows)

    assert set(evidence) == {('p1', 1)}
    assert evidence[('p1', 1)].renal_negative_adequate is True
    assert evidence[('p1', 1)].renal_maximum_ascertained is False
    assert load_episode_evidence(None, windows) == {}
    with pytest.raises(FileNotFoundError, match='Configured outcome evidence CSV not found'):
        load_episode_evidence(tmp_path / 'absent.csv', windows)


@pytest.mark.parametrize('changes', [
    {'patient_id': ''}, {'patient_id': 'missing'}, {'operation_id': '01'}, {'operation_id': '2'},
    {'renal_followup_end_minutes': 'nan'}, {'renal_negative_adequate': 'yes'},
    {'provenance': ''}, {'termination': 'live', 'verified_death_minutes': '30'},
    {'termination': 'intraoperative_death', 'verified_death_minutes': '61'},
    {'verified_death_minutes': '90', 'survival_verified_through_minutes': '90'},
])
def test_reviewed_evidence_rejects_bad_keys_or_claims(tmp_path, changes):
    from src.preprocessing.inputsModel.outcomes import load_episode_evidence
    from src.preprocessing.operation_metadata import OperationWindow

    path = tmp_path / 'evidence.csv'
    evidence_file(path, [changes])
    with pytest.raises(ValueError):
        load_episode_evidence(path, {'p1': (OperationWindow(1, 0, 60, None),)})


def test_duplicate_evidence_rows_fail_even_if_identical(tmp_path):
    from src.preprocessing.inputsModel.outcomes import load_episode_evidence
    from src.preprocessing.operation_metadata import OperationWindow

    path = tmp_path / 'evidence.csv'
    evidence_file(path, [{}, {}])
    with pytest.raises(ValueError, match='Duplicate'):
        load_episode_evidence(path, {'p1': (OperationWindow(1, 0, 60, None),)})


def test_real_operation_builder_retains_independent_known_targets(tmp_path):
    from src.preprocessing.inputsModel.builder import build

    setup_builder(tmp_path)
    labels = tmp_path / 'data/labels/aki_labels.csv'
    labels.write_text('patient_id,operation_id,aki_stage\np1,1,\np1,2,2\np2,1,0\n', encoding='utf8')
    evidence_file(tmp_path / 'data/labels/review.csv', [
        {'termination': 'live', 'verified_death_minutes': '120', 'provenance': 'p1-operation-1'},
        {'operation_id': '2', 'termination': 'live', 'verified_death_minutes': '400',
         'provenance': 'p1-operation-2'},
        {'patient_id': 'p2', 'termination': 'live', 'survival_verified_through_minutes': '120',
         'provenance': 'p2-operation-1'},
    ])
    path = tmp_path / 'config/inputsModel.ini'
    path.write_text(path.read_text(encoding='utf8') +
                    '\n[outcomes]\nmortality_window_hours = 1\nevidence_csv = data/labels/review.csv\n',
                    encoding='utf8')

    report = build(load_config(path))
    tables = [read_rows(file) for file in report['input_files']]
    unknown_renal = tables[0][0]
    assert (unknown_renal['B_i'], unknown_renal['D_i'], unknown_renal['G_i']) == ('', '1', '0')
    assert (unknown_renal['aki_label'], unknown_renal['mortality_label'],
            unknown_renal['favourable_label']) == ('', '1', '-1')
    assert unknown_renal['aki_status'] == 'unknown'
    assert unknown_renal['mortality_status'] == 'determined'
    assert (tables[0][1]['B_i'], tables[0][1]['D_i'], tables[0][1]['G_i']) == ('0', '0', '1')
    assert (tables[1][0]['aki_label'], tables[1][0]['mortality_label']) == ('1', '1')
    sidecar = read_rows(report['operation_labels_file'])
    assert [(row['patient_id'], row['operation_id'], row['D_i']) for row in sidecar] == [
        ('p1', '1', '1'), ('p2', '1', '0'), ('p1', '2', '1')]
    assert [(row['patient_id'], row['operation_id'], row['B_i'], row['D_i'], row['G_i'],
             row['aki_status'], row['mortality_status'], row['favourable_status'])
            for row in sidecar] == [
        ('p1', '1', '', '1', '0', 'unknown', 'determined', 'determined'),
        ('p2', '1', '0', '0', '1', 'determined', 'determined', 'determined'),
        ('p1', '2', '1', '1', '0', 'determined', 'determined', 'determined'),
    ]
    assert [(row['patient_id'], row['operation_id'], row['outcome_evidence_provenance'])
            for row in sidecar] == [
        ('p1', '1', 'p1-operation-1'),
        ('p2', '1', 'p2-operation-1'),
        ('p1', '2', 'p1-operation-2'),
    ]


def test_combined_builder_keeps_binary_positive_with_unknown_severity(tmp_path):
    from src.preprocessing.inputsModel.builder import build

    setup_builder(tmp_path)
    labels = tmp_path / 'data/labels/aki_labels.csv'
    labels.write_text('patient_id,operation_id,aki_stage\np1,1,1\np1,2,\np2,1,\n', encoding='utf8')
    path = tmp_path / 'config/inputsModel.ini'
    path.write_text(path.read_text(encoding='utf8').replace(
        'postoperative_mode = each', 'postoperative_mode = combined'), encoding='utf8')

    report = build(load_config(path))

    with open(report['input_file'], newline='', encoding='utf8') as stream:
        patients = {row['patient_id']: row for row in csv.DictReader(stream)}
    p1 = patients['p1']
    assert (p1['B_i'], p1['D_i'], p1['G_i']) == ('1', '', '0')
    assert (p1['aki_label'], p1['mortality_label'], p1['favourable_label']) == ('1', '', '-1')
    assert (p1['label_status'], p1['aki_status'], p1['aki_stage_status']) == (
        'unknown', 'determined', 'unknown')
    with open(report['operation_labels_file'], newline='', encoding='utf8') as stream:
        sidecar = list(csv.DictReader(stream))
    assert [(row['patient_id'], row['operation_id'], row['B_i'], row['aki_status'])
            for row in sidecar if row['patient_id'] == 'p1'] == [
        ('p1', '1', '1', 'determined'), ('p1', '2', '', 'unknown')]


def test_missing_configured_evidence_fails_before_csv_outputs(tmp_path):
    from src.preprocessing.inputsModel.builder import build

    setup_builder(tmp_path)
    path = tmp_path / 'config/inputsModel.ini'
    path.write_text(path.read_text(encoding='utf8') +
                    '\n[outcomes]\nevidence_csv = missing.csv\n', encoding='utf8')
    with pytest.raises(FileNotFoundError, match='Configured outcome evidence CSV not found'):
        build(load_config(path))
    assert not (tmp_path / 'results/inputsModel').exists()
