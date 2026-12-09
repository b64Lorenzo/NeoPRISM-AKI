import csv

import pytest

from src.preprocessing.inputsModel.clinical_labels import ClinicalLabelConfig
from src.preprocessing.inputsModel.label_strategy import LabelSettings, resolve_labels


def test_external_operation_key_is_not_discarded_without_episode_metadata(tmp_path):
    external = tmp_path / 'adjudications.csv'
    external.write_text('patient_id,operation_id,aki_label\nsynthetic,2,1\n', encoding='utf8')
    with pytest.raises(ValueError, match='operation|episode'):
        resolve_labels(tmp_path, ['synthetic'], LabelSettings(source='external', csv_path=external))


def test_patient_level_binary_external_label_does_not_invent_an_ordinal_stage(tmp_path):
    external = tmp_path / 'adjudications.csv'
    external.write_text('patient_id,aki_label\np1,+1\n', encoding='utf8')

    result = resolve_labels(
        tmp_path, ['p1'], LabelSettings(source='external', csv_path=external)
    )['p1']

    assert result['binary_label'] == 1
    assert result['stage'] is None


def write_operations(root):
    with (root / 'operations.csv').open('w', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['patient_id', 'operation_id', 'operation_start_minutes', 'operation_end_minutes', 'postoperative_end_minutes'])
        writer.writerows([
            ['p1', 1, 0, 60, 300],
            ['p1', 2, 300, 360, 500],
        ])
    (root / 'summary.csv').write_text(
        'patient_id,operation_count\np1,2\n', encoding='utf8'
    )


def write_external(path, rows, header='patient_id,operation_id,aki_label'):
    path.write_text(header + '\n' + '\n'.join(rows) + '\n', encoding='utf8')


def test_first_mode_rejects_patient_only_external_label(tmp_path):
    write_operations(tmp_path)
    external = tmp_path / 'adjudications.csv'
    write_external(external, ['p1,+1'], header='patient_id,aki_label')

    with pytest.raises(ValueError, match='first.*operation_id'):
        resolve_labels(
            tmp_path, ['p1'], LabelSettings(
                source='external', csv_path=external,
                clinical=ClinicalLabelConfig(postoperative_mode='first'),
            ),
        )



@pytest.mark.parametrize('source', ['external_override', 'consensus'])
def test_automatic_observed_stage_keeps_separate_provenance_across_source_merging(
    tmp_path, monkeypatch, source
):
    from src.preprocessing.inputsModel import label_strategy

    write_operations(tmp_path)
    external = tmp_path / 'adjudications.csv'
    write_external(external, ['p1,1,1', 'p1,2,0'])
    monkeypatch.setattr(label_strategy, 'derive_labels', lambda *_, **__: {
        'p1': {
            'operations': {
                1: {
                    'operation_id': 1, 'stage': None, 'binary_label': 1,
                    'aki_observed_stage': 2, 'highest_observed_stage': 2,
                    'aki_observed_stage_status': 'determined',
                    'aki_observed_stage_reason': 'provisional_creatinine_observed_stage',
                },
                2: {
                    'operation_id': 2, 'stage': None, 'binary_label': -1,
                    'aki_observed_stage': 0, 'highest_observed_stage': 0,
                    'aki_observed_stage_status': 'determined',
                    'aki_observed_stage_reason': 'provisional_creatinine_observed_stage',
                },
            },
        },
    })

    result = resolve_labels(
        tmp_path, ['p1'], LabelSettings(
            source=source, csv_path=external, kind='kdigo_stage',
            clinical=ClinicalLabelConfig(postoperative_mode='first', assessment='provisional'),
        ),
    )['p1']
    operation = result['operations'][1]

    assert operation['stage'] == 1
    assert operation['automatic_aki_observed_stage'] == 2
    assert operation['assessment'] == 'provisional'
    assert operation['assessment_provenance'] == 'creatinine_provisional_component'
    if source == 'external_override':
        assert operation['aki_observed_stage'] == 2
        assert operation['aki_observed_stage_status'] == 'determined'
    else:
        assert operation['aki_observed_stage'] is None
        assert operation['aki_observed_stage_status'] == 'suppressed_discordant_consensus'
        assert operation['aki_observed_stage_reason'] == 'discordant_external_stage'


def test_external_adjudication_marks_creatinine_assessment_not_applicable(tmp_path):
    write_operations(tmp_path)
    external = tmp_path / 'adjudications.csv'
    write_external(external, ['p1,1,1', 'p1,2,0'])

    result = resolve_labels(
        tmp_path, ['p1'], LabelSettings(
            source='external', csv_path=external, kind='kdigo_stage',
            clinical=ClinicalLabelConfig(postoperative_mode='first'),
        ),
    )['p1']

    assert result['assessment'] == 'not_applicable'
    assert result['assessment_provenance'] == 'external_adjudication'
    assert result['aki_observed_stage'] is None


def test_operation_keyed_stages_are_selected_after_independent_adjudication(tmp_path):
    write_operations(tmp_path)
    external = tmp_path / 'adjudications.csv'
    write_external(external, ['p1,1,2', 'p1,2,0'])

    result = resolve_labels(
        tmp_path,
        ['p1'],
        LabelSettings(
            source='external',
            csv_path=external,
            kind='kdigo_stage',
            clinical=ClinicalLabelConfig(postoperative_mode='combined'),
        ),
    )['p1']

    assert result['stage'] == 2
    assert result['binary_label'] == 1
    assert result['operations'][1]['stage'] == 2
    assert result['operations'][2]['stage'] == 0


def test_operation_keyed_binary_labels_are_not_converted_to_ordinal_stages(tmp_path):
    write_operations(tmp_path)
    external = tmp_path / 'adjudications.csv'
    write_external(external, ['p1,1,+1', 'p1,2,-1'])

    result = resolve_labels(
        tmp_path,
        ['p1'],
        LabelSettings(
            source='external',
            csv_path=external,
            kind='binary',
            clinical=ClinicalLabelConfig(postoperative_mode='each'),
        ),
    )['p1']

    assert result['stage'] is None
    assert result['binary_label'] is None
    assert result['operations'][1]['stage'] is None
    assert result['operations'][1]['binary_label'] == 1
    assert result['operations'][2]['binary_label'] == -1


@pytest.mark.parametrize('source', ['external', 'external_override', 'consensus'])
def test_patient_only_external_label_is_not_broadcast_to_operation_rows(tmp_path, source):
    write_operations(tmp_path)
    external = tmp_path / 'adjudications.csv'
    write_external(external, ['p1,1'], header='patient_id,aki_label')

    with pytest.raises(ValueError, match='operation_id'):
        resolve_labels(
            tmp_path,
            ['p1'],
            LabelSettings(
                source=source,
                csv_path=external,
                clinical=ClinicalLabelConfig(postoperative_mode='each'),
            ),
        )


def test_external_operation_id_must_exist_in_authoritative_index(tmp_path):
    write_operations(tmp_path)
    external = tmp_path / 'adjudications.csv'
    write_external(external, ['p1,3,2'])

    with pytest.raises(ValueError, match='operation_id'):
        resolve_labels(tmp_path, ['p1'], LabelSettings(
            source='external', csv_path=external, kind='kdigo_stage'
        ))


def test_combined_binary_external_positive_survives_unknown_operation(tmp_path):
    write_operations(tmp_path)
    external = tmp_path / 'adjudications.csv'
    write_external(external, ['p1,1,+1'])

    result = resolve_labels(
        tmp_path,
        ['p1'],
        LabelSettings(
            source='external',
            csv_path=external,
            kind='binary',
            clinical=ClinicalLabelConfig(postoperative_mode='combined'),
        ),
    )['p1']

    assert result['status'] == 'unknown'
    assert result['aki_status'] == 'determined'
    assert result['binary_label'] == 1
    assert result['B_i'] == 1
    assert result['G_i'] == 0
    assert result['stage'] is None
    assert result['aki_stage_status'] == 'unknown'
    assert result['operations'][1]['binary_label'] == 1
    assert result['operations'][2]['binary_label'] is None


def test_combined_stage_three_establishes_ceiling_despite_missing_operation(tmp_path):
    write_operations(tmp_path)
    external = tmp_path / 'adjudications.csv'
    write_external(external, ['p1,1,3'])

    result = resolve_labels(
        tmp_path,
        ['p1'],
        LabelSettings(
            source='external',
            csv_path=external,
            kind='kdigo_stage',
            clinical=ClinicalLabelConfig(postoperative_mode='combined'),
        ),
    )['p1']

    assert result['stage'] == 3
    assert result['binary_label'] == 1
    assert result['status'] == 'determined'
    assert result['operations'][2]['stage'] is None


@pytest.mark.parametrize('source', ['external_override', 'consensus'])
def test_operation_keyed_binary_source_modes_keep_binary_and_stage_distinct(tmp_path, monkeypatch, source):
    from src.preprocessing.inputsModel import label_strategy

    write_operations(tmp_path)
    external = tmp_path / 'adjudications.csv'
    write_external(external, ['p1,1,-1', 'p1,2,+1'])
    monkeypatch.setattr(label_strategy, 'derive_labels', lambda *_, **__: {
        'p1': {
            'operations': {
                1: {'operation_id': 1, 'stage': 0, 'status': 'determined', 'binary_label': -1},
                2: {'operation_id': 2, 'stage': 2, 'status': 'determined', 'binary_label': 1},
            },
        },
    })

    result = resolve_labels(
        tmp_path,
        ['p1'],
        LabelSettings(
            source=source,
            csv_path=external,
            kind='binary',
            clinical=ClinicalLabelConfig(postoperative_mode='each'),
        ),
    )['p1']

    expected_stages = [None, None] if source == 'external_override' else [0, 2]
    assert [result['operations'][operation_id]['stage'] for operation_id in (1, 2)] == expected_stages
    assert [result['operations'][operation_id]['binary_label'] for operation_id in (1, 2)] == [-1, 1]


def test_combined_override_aggregates_binary_coverage_separately_from_stage(
    tmp_path, monkeypatch
):
    from src.preprocessing.inputsModel import label_strategy

    write_operations(tmp_path)
    external = tmp_path / 'adjudications.csv'
    write_external(external, ['p1,1,+1'])
    monkeypatch.setattr(label_strategy, 'derive_labels', lambda *_, **__: {
        'p1': {
            'operations': {
                1: {'operation_id': 1, 'stage': None, 'binary_label': None,
                    'status': 'unknown', 'reason': 'no_clinical_label'},
                2: {'operation_id': 2, 'stage': 0, 'binary_label': -1,
                    'status': 'determined', 'reason': 'creatinine_only',
                    'highest_observed_stage': 0},
            },
        },
    })

    result = resolve_labels(
        tmp_path,
        ['p1'],
        LabelSettings(
            source='external_override',
            csv_path=external,
            kind='binary',
            clinical=ClinicalLabelConfig(postoperative_mode='combined'),
        ),
    )['p1']

    assert result['binary_label'] == 1
    assert result['stage'] is None
    assert result['status'] == 'unknown'
    assert result['aki_status'] == 'determined'
    assert result['highest_observed_stage'] == 0
    assert result['G_i'] == 0
    assert [result['operations'][op]['binary_label'] for op in (1, 2)] == [1, -1]


def test_combined_patient_label_does_not_override_intraoperative_death(tmp_path):
    from src.preprocessing.inputsModel.outcomes import EVIDENCE_COLUMNS, OutcomeConfig

    with (tmp_path / 'operations.csv').open('w', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['patient_id', 'operation_id', 'operation_start_minutes',
                         'operation_end_minutes', 'postoperative_end_minutes'])
        writer.writerow(['p1', 1, 0, 60, ''])
    external = tmp_path / 'adjudications.csv'
    external.write_text('patient_id,aki_label\np1,+1\n', encoding='utf8')
    evidence = tmp_path / 'review.csv'
    with evidence.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=EVIDENCE_COLUMNS)
        writer.writeheader()
        writer.writerow({
            'patient_id': 'p1', 'operation_id': 1,
            'termination': 'intraoperative_death',
            'renal_followup_end_minutes': '', 'renal_negative_adequate': '',
            'renal_maximum_ascertained': '', 'verified_death_minutes': 60,
            'survival_verified_through_minutes': '',
            'provenance': 'synthetic intraoperative death review',
        })

    result = resolve_labels(
        tmp_path, ['p1'], LabelSettings(
            source='external', csv_path=external, kind='binary',
            clinical=ClinicalLabelConfig(postoperative_mode='combined'),
            outcomes=OutcomeConfig(mortality_window_hours=1, evidence_csv=evidence),
        )
    )['p1']

    assert result['B_i'] is None
    assert result['aki_status'] == 'unknown'
    assert result['D_i'] == 1
    assert result['G_i'] == 0


def test_later_intraoperative_death_does_not_erase_patient_level_positive_in_combined(tmp_path):
    from src.preprocessing.inputsModel.outcomes import EVIDENCE_COLUMNS, OutcomeConfig

    write_operations(tmp_path)
    external = tmp_path / 'adjudications.csv'
    external.write_text('patient_id,aki_label\np1,+1\n', encoding='utf8')
    evidence = tmp_path / 'review.csv'
    with evidence.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=EVIDENCE_COLUMNS)
        writer.writeheader()
        writer.writerows([
            {'patient_id': 'p1', 'operation_id': 1, 'termination': 'live',
             'renal_followup_end_minutes': 300, 'provenance': 'synthetic live review'},
            {'patient_id': 'p1', 'operation_id': 2, 'termination': 'intraoperative_death',
             'verified_death_minutes': 360, 'provenance': 'synthetic later death review'},
        ])

    result = resolve_labels(
        tmp_path, ['p1'], LabelSettings(
            source='external', csv_path=external, kind='binary',
            clinical=ClinicalLabelConfig(postoperative_mode='combined'),
            outcomes=OutcomeConfig(mortality_window_hours=1, evidence_csv=evidence),
        )
    )['p1']

    assert result['B_i'] == 1
    assert result['D_i'] == 1
    assert result['G_i'] == 0
    assert all(row['B_i'] is None for row in result['operations'].values())
