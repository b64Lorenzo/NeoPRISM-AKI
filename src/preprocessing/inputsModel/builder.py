"""One row per patient/episode; no model fitting in this stage."""
import csv
import json
import re
from collections import defaultdict
from statistics import mean, median

from src.preprocessing.inputsModel.config import InputConfig
from src.preprocessing.inputsModel.label_strategy import resolve_labels
from src.preprocessing.operation_metadata import load_operation_windows
from src.preprocessing.parameters.config import load_config as load_parameter_config
from src.preprocessing.plotting.data import load_observations
from src.preprocessing.plotting.selection import ParameterInfo


def _aggregate(rows, kind, how):
    if not rows:
        return ''
    if kind in ('numeric','timeseries'):
        values=[r.numeric_value for r in rows if r.numeric_value is not None]
        if not values: return ''
        if how=='patient_mean': return format(mean(values),'.12g')
        if how=='patient_median': return format(median(values),'.12g')
        if how=='patient_min': return format(min(values),'.12g')
        if how=='patient_max': return format(max(values),'.12g')
        if how=='patient_first': return format(values[0],'.12g')
        if how=='patient_last': return format(values[-1],'.12g')
    # Categorical features: select first/last nonempty observation, never average.
    values=[r.value for r in rows if r.value.strip()]
    return (values[-1] if how=='patient_last' else values[0]) if values else ''


def _operation_label_rows(labels, source):
    rows = []
    for patient, result in labels.items():
        for operation_id, outcome in sorted(result.get('operations', {}).items()):
            rows.append({
                'patient_id': patient,
                'operation_id': operation_id,
                'aki_label': outcome.get('binary_label'),
                'aki_stage': outcome.get('stage'),
                'label_status': outcome.get('status', 'unknown'),
                'label_reason': outcome.get('reason', 'no_operation_label'),
                'aki_evidence': result.get('aki_evidence', 'unknown'),
                'highest_observed_stage': result.get('highest_observed_stage'),
                'operation_count': result.get('operation_count'),
                'assessed_operations': result.get('assessed_operations'),
                'postoperative_mode': result.get('postoperative_mode'),
                'label_source': source,
            })
    return rows


def _build_each_operation(config, catalog, *, require_labels):
    extraction = load_parameter_config(config.parameters_ini)
    if extraction.operation_mode != 'independent':
        raise ValueError(
            'postoperative_mode = each requires extraction operation_mode = independent'
        )
    if extraction.postoperative_mode != 'each':
        raise ValueError(
            'postoperative_mode = each requires extraction postoperative_mode = each'
        )
    views = config.extracted_dir / 'views' / 'operations'
    operation_views = []
    for path in sorted(views.glob('operation_*')):
        match = re.fullmatch(r'operation_([0-9]{3,})', path.name)
        if match is None or int(match.group(1)) < 1:
            raise ValueError(f'Invalid operation view directory: {path.name}')
        operation_id = int(match.group(1))
        observations, patients = load_observations(path, catalog)
        windows = load_operation_windows(path, patients)
        operation_starts = {}
        for patient in patients:
            patient_windows = windows[patient]
            if [window.operation_id for window in patient_windows] != [operation_id]:
                raise ValueError(f'Operation view {path.name} has inconsistent metadata for {patient}')
            start = patient_windows[0].start
            if config.cutoff_minutes is not None and start is None:
                raise ValueError('cutoff_minutes requires a known operation start in every operation view')
            operation_starts[patient] = start
        operation_views.append((operation_id, path, observations, patients, operation_starts))
    if not operation_views:
        raise ValueError(f'No independent operation views found under {views}')

    all_patients = sorted({patient for _, _, _, patients, _ in operation_views for patient in patients})
    labels = (
        resolve_labels(config.extracted_dir, all_patients, config.label_settings)
        if require_labels else {}
    )
    stale_patient_tables = [
        config.output_dir / 'patients_labeled.csv',
        config.output_dir / 'patients_unlabeled.csv',
    ]
    if any(path.exists() for path in stale_patient_tables):
        raise ValueError(
            'A pooled patient-level matrix already exists beside per-operation outputs; '
            'move or remove that stale pooled artifact explicitly before continuing'
        )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    report_tables = {}
    input_files = []
    operation_label_rows = []
    missing = defaultdict(int)
    counts = {-1: 0, 1: 0}
    unlabeled = 0
    all_patients_seen = set()

    for operation_id, view, observations, patients, operation_starts in operation_views:
        grouped = defaultdict(list)
        for row in observations:
            if config.cutoff_minutes is not None and row.phase == 'intraoperative':
                operation_start = operation_starts[row.patient_id]
                if (row.timestamp is None or operation_start is None
                        or row.timestamp - operation_start > config.cutoff_minutes):
                    continue
            grouped[(row.patient_id, row.key)].append(row)
        for rows in grouped.values():
            rows.sort(key=lambda row: (row.timestamp is None, row.timestamp if row.timestamp is not None else 0))

        output = config.output_dir / 'operations' / f'operation_{operation_id:03d}' / (
            'patients_labeled.csv' if require_labels else 'patients_unlabeled.csv'
        )
        fields = ['patient_id', *config.features]
        if require_labels:
            fields += ['aki_label', 'aki_stage', 'label_status', 'label_reason', 'aki_evidence']
        output.parent.mkdir(parents=True, exist_ok=True)
        labeled_count = {-1: 0, 1: 0}
        missing_count = defaultdict(int)
        rows_written = []
        for patient in patients:
            row = {'patient_id': patient}
            for feature in config.features:
                values = grouped[(patient, feature)]
                row[feature] = _aggregate(values, catalog[feature].type, config.aggregation)
                if not row[feature]:
                    missing_count[feature] += 1
            if require_labels:
                result = labels.get(patient, {})
                outcome = result.get('operations', {}).get(operation_id, {})
                binary = outcome.get('binary_label')
                stage = outcome.get('stage')
                row['aki_label'] = '' if binary is None else binary
                row['aki_stage'] = '' if stage is None else stage
                row['label_status'] = outcome.get('status', 'unknown')
                row['label_reason'] = outcome.get('reason', 'no_operation_label')
                row['aki_evidence'] = result.get('aki_evidence', 'unknown')
                if binary is None:
                    unlabeled += 1
                else:
                    counts[binary] += 1
                    labeled_count[binary] += 1
                operation_label_rows.append({
                    'patient_id': patient,
                    'operation_id': operation_id,
                    'aki_label': row['aki_label'],
                    'aki_stage': row['aki_stage'],
                    'label_status': row['label_status'],
                    'label_reason': row['label_reason'],
                    'aki_evidence': result.get('aki_evidence', 'unknown'),
                    'highest_observed_stage': result.get('highest_observed_stage'),
                    'operation_count': result.get('operation_count'),
                    'assessed_operations': result.get('assessed_operations'),
                    'postoperative_mode': result.get('postoperative_mode'),
                    'label_source': config.label_settings.source if config.label_settings else '',
                })
            rows_written.append(row)
            all_patients_seen.add(patient)

        with output.open('w', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows_written)
        input_files.append(str(output))
        missing.update(missing_count)
        report_tables[str(operation_id)] = {
            'operation_id': operation_id,
            'input_file': str(output),
            'patients': len(patients),
            'labeled_no_aki': labeled_count[-1] if require_labels else None,
            'labeled_aki': labeled_count[1] if require_labels else None,
            'unlabeled_patients': len(patients) - sum(labeled_count.values()) if require_labels else None,
        }

    sidecar = None
    if require_labels:
        sidecar = config.output_dir / 'operation_labels.csv'
        sidecar_fields = [
            'patient_id', 'operation_id', 'aki_label', 'aki_stage', 'label_status',
            'label_reason', 'aki_evidence', 'highest_observed_stage', 'operation_count',
            'assessed_operations', 'postoperative_mode', 'label_source',
        ]
        with sidecar.open('w', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, fieldnames=sidecar_fields)
            writer.writeheader()
            writer.writerows(operation_label_rows)
    else:
        (config.output_dir / 'operation_labels.csv').unlink(missing_ok=True)

    report = {
        'input_file': None,
        'input_files': input_files,
        'operation_labels_file': str(sidecar) if sidecar is not None else None,
        'patients': sum(table['patients'] for table in report_tables.values()),
        'unique_patients': len(all_patients_seen),
        'features': list(config.features),
        'missing_by_feature': dict(missing),
        'unlabeled_patients': unlabeled if require_labels else None,
        'labeled_no_aki': counts[-1] if require_labels else None,
        'labeled_aki': counts[1] if require_labels else None,
        'cutoff_minutes': config.cutoff_minutes,
        'label_kind': config.label_kind if require_labels else None,
        'label_source': config.label_settings.source if require_labels else None,
        'postoperative_mode': 'each',
        'operation_tables': report_tables,
    }
    (config.output_dir / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report


def build(config: InputConfig, *, require_labels: bool=True) -> dict:
    params=load_parameter_config(config.parameters_ini)
    catalog={}
    for par in params.parameters:
        phases=getattr(par,'phases',None) or tuple(x.strip() for x in par.phase.split(','))
        for phase in phases:
            key=f'{phase}/{par.id}'
            if key in config.features:
                catalog[key]=ParameterInfo(par.id,phase,par.type,par.unit,tuple(par.source_fields),(),())
    unknown=set(config.features)-set(catalog)
    if unknown:
        raise ValueError(f'Unknown feature parameter-phase IDs: {sorted(unknown)}')
    if (config.label_settings is not None
            and config.label_settings.clinical.postoperative_mode == 'each'):
        return _build_each_operation(config, catalog, require_labels=require_labels)
    observations,patients=load_observations(config.extracted_dir,catalog)
    if require_labels:
        if config.label_settings is None:
            raise ValueError('Label settings are required when require_labels=True')
        labels = resolve_labels(config.extracted_dir, patients, config.label_settings)
    else:
        labels = {}
    operation_label_rows = (
        _operation_label_rows(
            labels, config.label_settings.source if config.label_settings is not None else ''
        )
        if require_labels else []
    )
    grouped=defaultdict(list)
    for row in observations:
        if (config.cutoff_minutes is not None and row.phase == 'intraoperative'
                and (row.timestamp is None or row.timestamp > config.cutoff_minutes)):
            continue
        grouped[(row.patient_id,row.key)].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda r:(r.timestamp is None, r.timestamp if r.timestamp is not None else 0))
    config.output_dir.mkdir(parents=True,exist_ok=True)
    output=config.output_dir/('patients_labeled.csv' if require_labels else 'patients_unlabeled.csv')
    fields=['patient_id',*config.features]+(['aki_label','aki_stage','label_status','label_reason','aki_evidence'] if require_labels else [])
    excluded=0; counts={-1:0,1:0}; missing: defaultdict[str, int] = defaultdict(int)
    with output.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for pid in patients:
            patient_row={'patient_id':pid}
            for feature in config.features:
                patient_row[feature]=_aggregate(grouped[(pid,feature)],catalog[feature].type,config.aggregation)
                if not patient_row[feature]: missing[feature]+=1
            if require_labels:
                result=labels.get(pid,{})
                label=result.get('binary_label')
                patient_row['aki_label']='' if label is None else label
                patient_row['aki_stage']='' if result.get('stage') is None else result['stage']
                patient_row['label_status']=result.get('status','unknown')
                patient_row['label_reason']=result.get('reason','no_label')
                patient_row['aki_evidence']=result.get('aki_evidence','unknown')
                if label is None: excluded+=1
                else: counts[label]+=1
            writer.writerow(patient_row)
    sidecar_path = config.output_dir / 'operation_labels.csv'
    if operation_label_rows:
        sidecar_fields = [
            'patient_id', 'operation_id', 'aki_label', 'aki_stage', 'label_status',
            'label_reason', 'aki_evidence', 'highest_observed_stage', 'operation_count',
            'assessed_operations', 'postoperative_mode', 'label_source',
        ]
        with sidecar_path.open('w', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, fieldnames=sidecar_fields)
            writer.writeheader()
            writer.writerows(operation_label_rows)
    else:
        sidecar_path.unlink(missing_ok=True)
    sidecar = sidecar_path if operation_label_rows else None
    report={'input_file':str(output),'patients':len(patients),'features':list(config.features),
        'missing_by_feature':dict(missing),'unlabeled_patients':excluded if require_labels else None,
        'labeled_no_aki':counts[-1] if require_labels else None,
        'labeled_aki':counts[1] if require_labels else None,
        'cutoff_minutes':config.cutoff_minutes,'label_kind':config.label_kind if require_labels else None,
        'label_source':config.label_settings.source if require_labels and config.label_settings else None,
        'operation_labels_file':str(sidecar) if sidecar is not None else None,
        'postoperative_mode':config.label_settings.clinical.postoperative_mode
            if require_labels and config.label_settings else None}
    (config.output_dir/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report
