import csv
from src.preprocessing.inputsModel.clinical_labels import ClinicalLabelConfig, derive_labels
from src.preprocessing.inputsModel.label_strategy import LabelSettings, resolve_labels
from src.models.rosenblatt_perceptron.training import read_matrix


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


def test_model_does_not_consume_label_metadata(tmp_path):
    f=tmp_path/'matrix.csv'
    f.write_text('patient_id,preoperative/age,aki_label,aki_stage,label_status,label_reason\np1,4,1,2,determined,creatinine_only\n')
    _,features=read_matrix(f)
    assert features==['preoperative/age']
