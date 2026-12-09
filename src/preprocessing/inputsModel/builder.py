"""One row per patient/episode; no model fitting in this stage."""
import csv
import json
import re
from collections import defaultdict
from statistics import mean, median

from src.models.contracts import RESEARCH_AUDIT_COLUMNS
from src.preprocessing.inputsModel.config import InputConfig
from src.preprocessing.inputsModel.label_strategy import resolve_labels
from src.preprocessing.operation_metadata import load_operation_windows
from src.preprocessing.parameters.config import load_config as load_parameter_config
from src.preprocessing.plotting.data import load_observations
from src.preprocessing.plotting.selection import ParameterInfo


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


TARGET_FIELDS = tuple(dict.fromkeys((
    'B_i', 'D_i', 'G_i', 'aki_label', 'mortality_label', 'favourable_label', 'aki_stage',
    'aki_observed_stage', 'aki_observed_stage_status', 'aki_observed_stage_reason',
    'assessment', 'assessment_provenance',
    'aki_status', 'aki_reason', 'aki_stage_status', 'aki_stage_reason',
    'mortality_status', 'mortality_reason', 'favourable_status', 'favourable_reason',
    'label_status', 'label_reason', 'aki_evidence',
    *RESEARCH_AUDIT_COLUMNS,
)))
EVIDENCE_FIELDS = (
    'termination', 'renal_followup_end_minutes', 'renal_negative_adequate',
    'renal_maximum_ascertained', 'verified_death_minutes',
    'survival_verified_through_minutes', 'outcome_evidence_provenance', 'mortality_window_hours',
)
SIDECAR_FIELDS = tuple(dict.fromkeys((
    'patient_id', 'operation_id', *TARGET_FIELDS, 'highest_observed_stage',
    *RESEARCH_AUDIT_COLUMNS, 'operation_count', 'assessed_operations',
    'postoperative_mode', 'label_source', *EVIDENCE_FIELDS,
)))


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


def _target_columns(outcome, evidence='unknown', selected=None):
    """Serialize independently known targets, leaving each unknown value blank."""
    selected = selected or {}
    result = {key: outcome.get(key) for key in TARGET_FIELDS}
    for key in RESEARCH_AUDIT_COLUMNS:
        value = selected.get(key) if key in {
            'selected_operation_id', 'selected_for_analysis', 'selection_policy',
            'selected_outcome_availability', 'selected_aki_observed_stage',
            'all_operation_highest_observed_stage',
        } else outcome.get(key)
        if value is None:
            value = selected.get(key)
        result[key] = value
    result.update(label_status=outcome.get('status', 'unknown'),
                  label_reason=outcome.get('reason', 'no_label'), aki_evidence=evidence)
    return {key: '' if value is None else value for key, value in result.items()}


def _outcome_availability(outcome):
    """Report availability without treating an unknown target as a negative."""
    targets = ('B_i', 'D_i', 'G_i', 'aki_label', 'mortality_label', 'favourable_label',
               'stage', 'aki_stage', 'aki_observed_stage')
    return 'available' if any(outcome.get(key) is not None for key in targets) else 'unknown'


def _assessment_summary(settings):
    """Describe label-policy provenance for the patient-matrix summary."""
    if settings is None:
        return {}
    if settings.source == 'external':
        assessment, provenance = 'not_applicable', 'external_adjudication'
    elif settings.source in {'external_override', 'consensus'}:
        assessment = settings.clinical.assessment
        provenance = f'creatinine_{assessment}_component'
    else:
        assessment = settings.clinical.assessment
        provenance = f'creatinine_{assessment}'
    return {'assessment': assessment, 'assessment_provenance': provenance}


def _sidecar_row(patient, operation_id, outcome, selected, source):
    """Keep every operation's targets and reviewed evidence keyed for audit."""
    audit = {key: outcome.get(key) for key in RESEARCH_AUDIT_COLUMNS}
    mode = selected.get('postoperative_mode')
    selected_id = selected.get('selected_operation_id')
    if mode == 'each':
        selected_id = operation_id
    audit.update(
        selected_operation_id=selected_id,
        selected_for_analysis=(
            str(operation_id) == str(selected_id) if selected_id is not None
            else mode in {'each', 'combined'}
        ),
        selection_policy=selected.get('selection_policy'),
        selected_outcome_availability=(
            _outcome_availability(outcome) if mode == 'each'
            else selected.get('selected_outcome_availability')
        ),
        selected_aki_observed_stage=(
            outcome.get('aki_observed_stage') if mode == 'each'
            else selected.get('selected_aki_observed_stage', selected.get('aki_observed_stage'))
        ),
        all_operation_highest_observed_stage=selected.get('all_operation_highest_observed_stage'),
        reference_timestamp_minutes=outcome.get('baseline_reference_timestamp_minutes'),
        reference_operation_id=outcome.get('baseline_reference_operation_id'),
        eligibility_reason=outcome.get('baseline_eligibility_reason'),
    )
    return {'patient_id': patient, 'operation_id': operation_id,
            **_target_columns(outcome, selected.get('aki_evidence', 'unknown'), selected),
            'highest_observed_stage': outcome.get('highest_observed_stage'),
            **audit,
            'operation_count': selected.get('operation_count'),
            'assessed_operations': selected.get('assessed_operations'),
            'postoperative_mode': selected.get('postoperative_mode'), 'label_source': source,
            **{key: outcome.get(key) for key in EVIDENCE_FIELDS}}


def _operation_label_rows(labels, source):
    """Flatten all resolved operation outcomes without filtering on AKI availability."""
    return [_sidecar_row(patient, operation_id, outcome, result, source)
            for patient, result in labels.items()
            for operation_id, outcome in sorted(result.get('operations', {}).items())]


def _read_first_view_metadata(view, patients, root_windows, view_windows):
    """Verify that operation_001 is a fresh, authoritative first-operation view."""
    summary_path = view / 'summary.csv'
    if not summary_path.is_file() or not (view / 'operations.csv').is_file():
        raise ValueError(
            f'Missing authoritative metadata in {view}; rerun parameter extraction '
            'with operation_mode = independent and postoperative_mode = first'
        )
    with summary_path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {
            'patient_id', 'operation_count', 'original_operation_count',
            'selected_operation_id', 'operation_mode', 'postoperative_mode',
        }
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(
                f'{summary_path} lacks first-view selection metadata; rerun parameter extraction'
            )
        rows = list(reader)
    metadata = {row['patient_id']: row for row in rows}
    if len(metadata) != len(rows) or set(metadata) != set(patients):
        raise ValueError(f'{summary_path} patient identities do not match the operation_001 view')

    def signature(window):
        """Normalize operation identity and boundary fields for view comparison."""
        return (
            window.operation_id, window.start, window.end, window.postoperative_end,
            window.preoperative_start, window.postoperative_transition,
            window.transition_status, window.admission_start_minutes,
            window.admission_end_minutes, window.admission_status,
        )

    for patient in patients:
        canonical = root_windows.get(patient, ())
        identifiers = [window.operation_id for window in canonical]
        if identifiers != list(range(1, len(identifiers) + 1)):
            raise ValueError(
                f'Inconsistent chronological operation IDs for {patient}; '
                'first mode requires contiguous IDs beginning at 1'
            )
        if not canonical or canonical[0].operation_id != 1:
            raise ValueError(f'No indexed operation 1 exists for {patient}')
        if (
            view_windows.get(patient, ()) != (canonical[0],)
            and tuple(map(signature, view_windows.get(patient, ()))) != (signature(canonical[0]),)
        ):
            raise ValueError(
                f'operation_001 metadata disagrees with canonical operation 1 for {patient}'
            )
        row = metadata[patient]
        try:
            operation_count = int(row['operation_count'])
            original_count = int(row['original_operation_count'])
            selected_id = int(row['selected_operation_id'])
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Invalid operation_001 selection metadata for {patient}') from exc
        if (operation_count != 1 or original_count != len(canonical) or selected_id != 1
                or row['operation_mode'] != 'independent'
                or row['postoperative_mode'] != 'first'):
            raise ValueError(
                f'operation_001 metadata is stale or mismatched for {patient}; '
                'rerun extraction with operation_mode = independent and postoperative_mode = first'
            )


def _build_first_operation(config, catalog, *, require_labels):
    """Build one patient row from the validated operation-1 extraction view."""
    if require_labels and config.label_settings is None:
        raise ValueError('Label settings are required when require_labels=True')
    extraction = load_parameter_config(config.parameters_ini)
    if extraction.operation_mode != 'independent' or extraction.postoperative_mode != 'first':
        raise ValueError(
            'First-operation inputs require parameter extraction configured with '
            'operation_mode = independent and postoperative_mode = first'
        )
    view = config.extracted_dir / 'views' / 'operations' / 'operation_001'
    if not view.is_dir():
        raise ValueError(
            f'Missing first-operation view {view}; rerun parameter extraction with '
            'operation_mode = independent and postoperative_mode = first'
        )
    observations, patients = load_observations(view, catalog)
    if not patients:
        raise ValueError(f'No patients with indexed operation 1 were found in {view}')
    root_windows = load_operation_windows(config.extracted_dir, patients)
    view_windows = load_operation_windows(view, patients)
    _read_first_view_metadata(view, patients, root_windows, view_windows)
    operation_starts = {patient: view_windows[patient][0].start for patient in patients}
    if config.cutoff_minutes is not None and any(
        start is None for start in operation_starts.values()
    ):
        raise ValueError('cutoff_minutes requires a known operation-1 start for every patient')

    _reject_stale_patient_tables(
        config.output_dir, postoperative_mode='first', require_labels=require_labels,
    )
    labels = (
        resolve_labels(config.extracted_dir, patients, config.label_settings)
        if require_labels else {}
    )
    operation_label_rows = _operation_label_rows(
        labels, config.label_settings.source if config.label_settings is not None else ''
    ) if require_labels else []
    patients, cohort_filter = (
        _cohort_patients(patients, labels, config, operation_id=1)
        if require_labels else (patients, None)
    )
    grouped = defaultdict(list)
    for row in observations:
        if config.cutoff_minutes is not None and row.phase == 'intraoperative':
            start = operation_starts[row.patient_id]
            if row.timestamp is None or start is None or row.timestamp - start > config.cutoff_minutes:
                continue
        grouped[(row.patient_id, row.key)].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda row: (row.timestamp is None,
                                   row.timestamp if row.timestamp is not None else 0))

    output = config.output_dir / (
        'patients_labeled.csv' if require_labels else 'patients_unlabeled.csv'
    )
    fields = ['patient_id', *config.features]
    if require_labels:
        fields.extend(TARGET_FIELDS)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    counts = {-1: 0, 1: 0}
    unlabeled = 0
    missing = defaultdict(int)
    with output.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for patient in patients:
            row = {'patient_id': patient}
            for feature in config.features:
                value = _aggregate(grouped[(patient, feature)], catalog[feature].type,
                                   config.aggregation)
                row[feature] = value
                if not value:
                    missing[feature] += 1
            if require_labels:
                result = labels.get(patient, {})
                row.update(_target_columns(result, result.get('aki_evidence', 'unknown'), result))
                binary = result.get('binary_label')
                if binary is None:
                    unlabeled += 1
                else:
                    counts[binary] += 1
            writer.writerow(row)

    sidecar_path = config.output_dir / 'operation_labels.csv'
    if operation_label_rows:
        with sidecar_path.open('w', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, fieldnames=SIDECAR_FIELDS)
            writer.writeheader()
            writer.writerows(operation_label_rows)
    else:
        sidecar_path.unlink(missing_ok=True)
    report = {
        'input_file': str(output),
        'input_files': [str(output)],
        'operation_labels_file': str(sidecar_path) if operation_label_rows else None,
        'patients': len(patients),
        'unique_patients': len(patients),
        'features': list(config.features),
        'missing_by_feature': {feature: missing.get(feature, 0) for feature in config.features},
        'unlabeled_patients': unlabeled if require_labels else None,
        'labeled_no_aki': counts[-1] if require_labels else None,
        'labeled_aki': counts[1] if require_labels else None,
        'cutoff_minutes': config.cutoff_minutes,
        'label_kind': config.label_kind if require_labels else None,
        'label_source': config.label_settings.source if require_labels else None,
        'postoperative_mode': 'first',
        'selected_operation_id': 1,
        'selection_policy': 'first indexed chronological operation',
    }
    if cohort_filter is not None:
        report['cohort_filter'] = cohort_filter
    if require_labels:
        report.update(_assessment_summary(config.label_settings))
    (config.output_dir / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report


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
        if require_labels:
            operation_label_rows.extend(
                _sidecar_row(patient, operation_id, labels.get(patient, {}).get('operations', {}).get(operation_id, {}),
                             labels.get(patient, {}), config.label_settings.source)
                for patient in patients)
        patients, cohort_filter = (_cohort_patients(patients, labels, config, operation_id)
                                   if require_labels else (patients, None))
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
                selected = {
                    **result,
                    'selected_operation_id': operation_id,
                    'selected_for_analysis': True,
                    'selected_outcome_availability': _outcome_availability(outcome),
                    'selected_aki_observed_stage': outcome.get('aki_observed_stage'),
                }
                row.update(_target_columns(
                    outcome, result.get('aki_evidence', 'unknown'), selected
                ))
                if binary is None:
                    unlabeled += 1
                else:
                    counts[binary] += 1
                    labeled_count[binary] += 1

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

        if cohort_filter is not None:
            report_tables[str(operation_id)]['cohort_filter'] = cohort_filter

    episode_count = sum(table['patients'] for table in report_tables.values())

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

    label_counts = (counts[-1], counts[1], unlabeled) if require_labels else (None, None, None)
    report = {
        'input_file': None,
        'input_files': input_files,
        'operation_labels_file': str(sidecar) if sidecar is not None else None,
        'patients': episode_count,
        'unique_patients': len(all_patients_seen),
        'features': list(config.features),
        'missing_by_feature': {
            feature: missing.get(feature, 0) for feature in config.features
        },
        'unlabeled_patients': label_counts[2],
        'labeled_no_aki': label_counts[0],
        'labeled_aki': label_counts[1],
        'cutoff_minutes': config.cutoff_minutes,
        'label_kind': config.label_kind if require_labels else None,
        'label_source': config.label_settings.source if require_labels else None,
        'postoperative_mode': 'each',
        'operation_tables': report_tables,
    }
    filters = [table['cohort_filter'] for table in report_tables.values() if 'cohort_filter' in table]
    if filters:
        report['cohort_filter'] = {'rule': 'pre_post_creatinine', **{
            key: sum(row[key] for row in filters)
            for key in ('input_rows', 'included_rows', 'excluded_rows')}}
    if require_labels:
        report.update(_assessment_summary(config.label_settings))
    (config.output_dir / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report


def _cohort_patients(patients, labels, config, operation_id=None):
    """Select labeled rows by episode availability without changing outcomes."""
    settings = config.label_settings
    if settings is None or not settings.clinical.require_pre_post_creatinine:
        return patients, None
    included = []
    for patient in patients:
        operations = labels.get(patient, {}).get('operations', {})
        if operation_id is not None:
            selected = [operations.get(operation_id, {})]
        elif settings.clinical.postoperative_mode == 'last':
            selected = [operations[max(operations)]] if operations else []
        else:
            selected = list(operations.values())
        if selected and all(row.get('creatinine_pre_post_eligible') is True for row in selected):
            included.append(patient)
    return included, {'rule': 'pre_post_creatinine', 'input_rows': len(patients),
                      'included_rows': len(included), 'excluded_rows': len(patients) - len(included)}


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
            and config.label_settings.clinical.postoperative_mode == 'first'):
        return _build_first_operation(config, catalog, require_labels=require_labels)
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
    patients, cohort_filter = (_cohort_patients(patients, labels, config)
                               if require_labels else (patients, None))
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
                patient_row.update(_target_columns(
                    result, result.get('aki_evidence', 'unknown'), result
                ))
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
    label_counts = (counts[-1], counts[1], excluded) if require_labels else (None, None, None)
    report = {
        'input_file': str(output),
        'patients': patient_count,
        'features': list(config.features),
        'missing_by_feature': {
            feature: missing.get(feature, 0) for feature in config.features
        },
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
    if cohort_filter is not None:
        report['cohort_filter'] = cohort_filter
    if require_labels:
        report.update(_assessment_summary(config.label_settings))
    (config.output_dir/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report
