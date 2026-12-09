import csv

import pytest

from src.models.rosenblatt_perceptron.training import read_matrix
from src.preprocessing.inputsModel.clinical_labels import (
    ClinicalLabelConfig,
    derive_labels,
)
from src.preprocessing.inputsModel.label_strategy import LabelSettings, resolve_labels


def create_patient(root, pid, pre, post, end=120):
    for phase,values in [('preoperative',pre),('postoperative',post)]:
        folder=root/phase;folder.mkdir(parents=True,exist_ok=True)
        with (folder/f'{pid}.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['time_minutes','parameter_id','value','unit','type','source_field'])
            for t,v in values:w.writerow([t,'kreatinine',v,'umol/L','numeric','epic.creatinine'])


def clinical_protocol(**overrides):
    settings = {
        'creatinine_parameter_id': 'kreatinine',
        'creatinine_unit': 'umol/L',
        'baseline_strategy': 'preoperative_last',
        'window_hours': 72,
        'assessment': 'strict',
        'threshold_profile': 'neonatal_2017',
    }
    settings.update(overrides)
    return ClinicalLabelConfig(**settings)


def reviewed_episode(followup_end, *, negative_adequate=True, maximum_ascertained=True):
    from src.preprocessing.inputsModel.outcomes import EpisodeEvidence

    return EpisodeEvidence(
        termination='live',
        renal_followup_end_minutes=followup_end,
        renal_negative_adequate=negative_adequate,
        renal_maximum_ascertained=maximum_ascertained,
        provenance='synthetic reviewed outcome evidence',
    )


def write_reviewed_evidence(path, patients):
    from src.preprocessing.inputsModel.outcomes import EVIDENCE_COLUMNS

    with path.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=EVIDENCE_COLUMNS)
        writer.writeheader()
        for patient, negative_adequate, maximum_ascertained in patients:
            writer.writerow({
                'patient_id': patient,
                'operation_id': '1',
                'termination': 'live',
                'renal_followup_end_minutes': '4440',
                'renal_negative_adequate': str(negative_adequate).lower(),
                'renal_maximum_ascertained': str(maximum_ascertained).lower(),
                'verified_death_minutes': '',
                'survival_verified_through_minutes': '',
                'provenance': f'synthetic review for {patient}',
            })


def test_creatinine_stage_and_missing(tmp_path):
    create_patient(tmp_path,'ref_1',[(-60,88.4)],[(180,176.8)])
    create_patient(tmp_path,'ref_2',[(-60,88.4)],[(180,88.4)])
    create_patient(tmp_path,'ref_3',[(-60,88.4)],[])
    (tmp_path/'summary.csv').write_text('patient_id,operation_end_minutes\nref_1,120\nref_2,120\nref_3,120\n')
    options = clinical_protocol()
    evidence = {
        ('ref_1', 1): reviewed_episode(4440),
        ('ref_2', 1): reviewed_episode(4440),
        ('ref_3', 1): reviewed_episode(4440, negative_adequate=False,
                                       maximum_ascertained=False),
    }
    r=derive_labels(tmp_path,['ref_1','ref_2','ref_3'],options,evidence)
    assert r['ref_1']['stage']==2
    assert r['ref_2']['stage']==0
    assert r['ref_3']['stage'] is None
    evidence_path = tmp_path / 'reviewed-evidence.csv'
    write_reviewed_evidence(evidence_path, [
        ('ref_1', True, True), ('ref_2', True, True), ('ref_3', False, False),
    ])
    from src.preprocessing.inputsModel.outcomes import OutcomeConfig
    labels=resolve_labels(tmp_path,['ref_1','ref_2','ref_3'],LabelSettings(
        source='creatinine', clinical=options,
        outcomes=OutcomeConfig(evidence_csv=evidence_path)))
    assert [labels[k]['binary_label'] for k in ['ref_1','ref_2','ref_3']]==[1,-1,None]


def test_neonatal_stage3_threshold(tmp_path):
    create_patient(tmp_path,'ref_1',[(-60,176.8)],[(3000,221.0)])
    (tmp_path/'summary.csv').write_text('patient_id,operation_end_minutes\nref_1,120\n')
    options = clinical_protocol()
    evidence = {('ref_1', 1): reviewed_episode(4440)}
    assert derive_labels(tmp_path,['ref_1'],options,evidence)['ref_1']['stage']==3
    assert derive_labels(tmp_path,['ref_1'],clinical_protocol(threshold_profile='kdigo_2012'),
                         evidence)['ref_1']['stage']==0



@pytest.mark.parametrize(
    ('allow_previous', 'expected_baseline', 'expected_stage'),
    [(True, 55 / 88.4, 1), (False, None, None)],
)
def test_lookback_reference_is_independent_of_phase_ownership(
    tmp_path, allow_previous, expected_baseline, expected_stage
):
    operations = tmp_path / 'operations.csv'
    operations.write_text(
        'patient_id,operation_id,operation_start_minutes,operation_end_minutes,'
        'postoperative_end_minutes,preoperative_start_minutes,transition_status\n'
        'p1,1,0,120,1000,,next_operation_start\n'
        'p1,2,1000,1060,1300,1000,unverified\n',
        encoding='utf8',
    )
    (tmp_path / 'summary.csv').write_text(
        'patient_id,operation_count,original_operation_count\np1,2,2\n', encoding='utf8'
    )
    create_patient(tmp_path, 'p1', [(-3000, 40)], [(950, 55), (1100, 90)])
    # Add authoritative episode keys to the synthetic canonical observations.
    for phase, operation_ids in (('preoperative', ['']), ('postoperative', ['1', '2'])):
        path = tmp_path / phase / 'p1.csv'
        rows = list(csv.DictReader(path.open(newline='', encoding='utf8')))
        for row, operation_id in zip(rows, operation_ids):
            row['operation_id'] = operation_id
        with path.open('w', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                'time_minutes', 'parameter_id', 'value', 'unit', 'type', 'source_field', 'operation_id',
            ])
            writer.writeheader()
            writer.writerows(rows)

    options = clinical_protocol(
        postoperative_mode='each', baseline_scope='pre_operation_lookback',
        baseline_lookback_hours=48, allow_previous_postoperative_reference=allow_previous,
        require_pre_post_creatinine=True,
    )
    result = derive_labels(tmp_path, ['p1'], options, simple_binary=True)['p1']['operations'][2]

    if expected_baseline is None:
        assert result.get('baseline_mg_dl') is None
        assert not result['creatinine_pre_post_eligible']
    else:
        assert result.get('baseline_mg_dl') == pytest.approx(expected_baseline)
        assert result['creatinine_pre_post_eligible'] is True
        assert result['baseline_reference_phase'] == 'postoperative'
        assert result['baseline_reference_operation_id'] == 1
        assert result['baseline_reference_timestamp_minutes'] == 950
        assert result['baseline_reference_original_value'] == 55
        assert result['baseline_reference_unit'] == 'umol/L'
        assert result['baseline_eligible_previous_postoperative_reading_count'] == 1
    assert result.get('aki_observed_stage') == expected_stage
    with (tmp_path / 'postoperative/p1.csv').open(newline='', encoding='utf8') as stream:
        postoperative_rows = list(csv.DictReader(stream))
    assert [(row['time_minutes'], row['operation_id']) for row in postoperative_rows] == [
        ('950', '1'), ('1100', '2'),
    ]

@pytest.mark.parametrize(
    ('admission_status', 'expected_timestamps', 'expected_boundary_status'),
    [
        ('verified', [950], 'verified_admission_start'),
        ('unverified', [920, 950], 'admission_boundary_unverified'),
    ],
)
def test_lookback_uses_only_verified_admission_start_as_lower_bound(
    admission_status, expected_timestamps, expected_boundary_status
):
    from src.preprocessing.inputsModel.clinical_labels import (
        CreatinineReading,
        _reference_readings,
    )
    from src.preprocessing.operation_metadata import OperationWindow

    window = OperationWindow(
        2, 1000, 1060, 1300, preoperative_start=1000,
        admission_start_minutes=930, admission_end_minutes=1500,
        admission_status=admission_status,
    )
    readings = [
        CreatinineReading(time, 1.0, 88.4, 'umol/L', 'preoperative', 2,
                          'synthetic.creatinine', 'observed')
        for time in (920, 950)
    ]
    options = clinical_protocol(
        baseline_scope='pre_operation_lookback', baseline_lookback_hours=48,
    )

    selection = _reference_readings(window, {'preoperative': readings}, options, (window,))

    assert [reading.timestamp for reading in selection.preoperation] == expected_timestamps
    assert selection.admission_boundary_status == expected_boundary_status


def test_model_does_not_consume_label_metadata(tmp_path):
    f=tmp_path/'matrix.csv'
    f.write_text('patient_id,preoperative/age,aki_label,aki_stage,label_status,label_reason\np1,4,1,2,determined,creatinine_only\n')
    _,features=read_matrix(f)
    assert features==['preoperative/age']
