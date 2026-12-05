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
from src.utils.privacy import MINIMUM_PUBLIC_COUNT, suppress_small_cell


def _aggregate(rows, kind, how):
    """Aggregate numeric series or select the configured categorical observation."""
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


TARGET_FIELDS = (
    'B_i', 'D_i', 'G_i', 'aki_label', 'mortality_label', 'favourable_label', 'aki_stage',
    'aki_status', 'aki_reason', 'aki_stage_status', 'aki_stage_reason',
    'mortality_status', 'mortality_reason', 'favourable_status', 'favourable_reason',
    'label_status', 'label_reason', 'aki_evidence',
)
EVIDENCE_FIELDS = (
    'termination', 'renal_followup_end_minutes', 'renal_negative_adequate',
    'renal_maximum_ascertained', 'verified_death_minutes',
    'survival_verified_through_minutes', 'outcome_evidence_provenance', 'mortality_window_hours',
)
SIDECAR_FIELDS = ('patient_id', 'operation_id', *TARGET_FIELDS, 'highest_observed_stage',
                  'operation_count', 'assessed_operations', 'postoperative_mode', 'label_source',
                  *EVIDENCE_FIELDS)


def _small_group_counts(total, counts):
    """Withhold all mutually exclusive category counts if any cell is small."""
    values = tuple(counts)
    if total < MINIMUM_PUBLIC_COUNT or any(value < MINIMUM_PUBLIC_COUNT for value in values):
        return (None,) * len(values)
    return values


def _missing_count_summary(features, missing, total, *, population_safe):
    """Publish missing cells only when the population and both sides are large enough."""
    if not population_safe:
        return {feature: None for feature in features}
    return {
        feature: suppress_small_cell(missing.get(feature, 0), total)
        for feature in features
    }


def _reject_stale_patient_tables(
    output_dir, *, postoperative_mode, require_labels, active_operation_ids=()
):
    """Refuse rebuilds that would leave patient-level tables from another mode."""
    expected_name = 'patients_labeled.csv' if require_labels else 'patients_unlabeled.csv'
    pooled_paths = (
        output_dir / 'patients_labeled.csv',
        output_dir / 'patients_unlabeled.csv',
    )
    operation_paths = sorted(
        (output_dir / 'operations').glob('operation_*/patients_*.csv')
    )
    stale = []
    if postoperative_mode == 'each':
        stale.extend(path for path in pooled_paths if path.exists())
        active = {f'operation_{operation_id:03d}' for operation_id in active_operation_ids}
        stale.extend(
            path for path in operation_paths
            if path.name != expected_name or path.parent.name not in active
        )
        if any(path in pooled_paths for path in stale):
            raise ValueError(
                'A pooled patient-level matrix already exists beside per-operation '
                'outputs; move or remove that stale pooled artifact explicitly before '
                'continuing'
            )
    else:
        stale.extend(
            path for path in pooled_paths
            if path.name != expected_name and path.exists()
        )
        stale.extend(operation_paths)

    if stale:
        raise ValueError(
            'Stale patient-level output tables remain from a different build mode; '
            'move or remove them explicitly before continuing'
        )


def _target_columns(outcome, evidence='unknown'):
    """Serialize independently known targets, leaving each unknown value blank."""
    result = {key: outcome.get(key) for key in TARGET_FIELDS}
    result.update(label_status=outcome.get('status', 'unknown'),
                  label_reason=outcome.get('reason', 'no_label'), aki_evidence=evidence)
    return {key: '' if value is None else value for key, value in result.items()}


def _sidecar_row(patient, operation_id, outcome, selected, source):
    """Keep every operation's targets and reviewed evidence keyed for audit."""
    return {'patient_id': patient, 'operation_id': operation_id,
            **_target_columns(outcome, selected.get('aki_evidence', 'unknown')),
            'highest_observed_stage': outcome.get('highest_observed_stage', outcome.get('stage')),
            'operation_count': selected.get('operation_count'),
            'assessed_operations': selected.get('assessed_operations'),
            'postoperative_mode': selected.get('postoperative_mode'), 'label_source': source,
            **{key: outcome.get(key) for key in EVIDENCE_FIELDS}}


def _operation_label_rows(labels, source):
    """Flatten all resolved operation outcomes without filtering on AKI availability."""
    return [_sidecar_row(patient, operation_id, outcome, result, source)
            for patient, result in labels.items()
            for operation_id, outcome in sorted(result.get('operations', {}).items())]


def _build_each_operation(config, catalog, *, require_labels):
    """Write per-operation feature tables and optionally audited labels."""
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
    _reject_stale_patient_tables(
        config.output_dir,
        postoperative_mode='each',
        require_labels=require_labels,
        active_operation_ids=[operation_id for operation_id, *_ in operation_views],
    )
    labels = (
        resolve_labels(config.extracted_dir, all_patients, config.label_settings)
        if require_labels else {}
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
            fields += list(TARGET_FIELDS)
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
                row.update(_target_columns(outcome, result.get('aki_evidence', 'unknown')))
                if binary is None:
                    unlabeled += 1
                else:
                    counts[binary] += 1
                    labeled_count[binary] += 1
                operation_label_rows.append(_sidecar_row(
                    patient, operation_id, outcome, result,
                    config.label_settings.source if config.label_settings else ''))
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

    episode_count = sum(table['patients'] for table in report_tables.values())
    # Per-operation groups can overlap; when there is more than one group,
    # publishing exact group sizes alongside their union can reveal a small
    # intersection even if every displayed group meets the threshold.
    operation_population_safe = (
        len(report_tables) == 1
        and len(all_patients_seen) >= MINIMUM_PUBLIC_COUNT
        and all(table['patients'] >= MINIMUM_PUBLIC_COUNT for table in report_tables.values())
    )
    operation_labels_safe = len(report_tables) == 1
    for table in report_tables.values():
        if require_labels:
            safe_counts = _small_group_counts(
                table['patients'],
                (table['labeled_no_aki'], table['labeled_aki'], table['unlabeled_patients']),
            )
            operation_labels_safe = operation_labels_safe and all(
                count is not None for count in safe_counts
            )
            table['labeled_no_aki'], table['labeled_aki'], table['unlabeled_patients'] = safe_counts
        if not operation_population_safe:
            table['patients'] = None

    sidecar = None
    if require_labels:
        sidecar = config.output_dir / 'operation_labels.csv'
        sidecar_fields = SIDECAR_FIELDS
        with sidecar.open('w', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, fieldnames=sidecar_fields)
            writer.writeheader()
            writer.writerows(operation_label_rows)
    else:
        (config.output_dir / 'operation_labels.csv').unlink(missing_ok=True)

    label_counts = (
        _small_group_counts(episode_count, (counts[-1], counts[1], unlabeled))
        if require_labels and operation_labels_safe else (None, None, None)
    )
    report = {
        'input_file': None,
        'input_files': input_files,
        'operation_labels_file': str(sidecar) if sidecar is not None else None,
        'patients': episode_count if operation_population_safe else None,
        'unique_patients': (
            len(all_patients_seen) if operation_population_safe else None
        ),
        'features': list(config.features),
        'missing_by_feature': _missing_count_summary(
            config.features, missing, episode_count, population_safe=operation_population_safe
        ),
        'unlabeled_patients': label_counts[2],
        'labeled_no_aki': label_counts[0],
        'labeled_aki': label_counts[1],
        'cutoff_minutes': config.cutoff_minutes,
        'label_kind': config.label_kind if require_labels else None,
        'label_source': config.label_settings.source if require_labels else None,
        'postoperative_mode': 'each',
        'operation_tables': report_tables,
    }
    (config.output_dir / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report


def build(config: InputConfig, *, require_labels: bool=True) -> dict:
    """Build patient-level feature tables and optionally include resolved labels."""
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
    _reject_stale_patient_tables(
        config.output_dir, postoperative_mode='pooled', require_labels=require_labels
    )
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
    fields=['patient_id',*config.features]+(list(TARGET_FIELDS) if require_labels else [])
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
                patient_row.update(_target_columns(result, result.get('aki_evidence', 'unknown')))
                if label is None: excluded+=1
                else: counts[label]+=1
            writer.writerow(patient_row)
    sidecar_path = config.output_dir / 'operation_labels.csv'
    if operation_label_rows:
        sidecar_fields = SIDECAR_FIELDS
        with sidecar_path.open('w', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, fieldnames=sidecar_fields)
            writer.writeheader()
            writer.writerows(operation_label_rows)
    else:
        sidecar_path.unlink(missing_ok=True)
    sidecar = sidecar_path if operation_label_rows else None
    patient_count = len(patients)
    label_counts = (
        _small_group_counts(patient_count, (counts[-1], counts[1], excluded))
        if require_labels else (None, None, None)
    )
    report = {
        'input_file': str(output),
        'patients': patient_count if patient_count >= MINIMUM_PUBLIC_COUNT else None,
        'features': list(config.features),
        'missing_by_feature': _missing_count_summary(
            config.features, missing, patient_count,
            population_safe=patient_count >= MINIMUM_PUBLIC_COUNT,
        ),
        'unlabeled_patients': label_counts[2],
        'labeled_no_aki': label_counts[0],
        'labeled_aki': label_counts[1],
        'cutoff_minutes': config.cutoff_minutes,
        'label_kind': config.label_kind if require_labels else None,
        'label_source': (
            config.label_settings.source if require_labels and config.label_settings else None
        ),
        'operation_labels_file': str(sidecar) if sidecar is not None else None,
        'postoperative_mode': (
            config.label_settings.clinical.postoperative_mode
            if require_labels and config.label_settings else None
        ),
    }
    (config.output_dir/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report
