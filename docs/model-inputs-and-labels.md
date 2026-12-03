# Patient-level model inputs and AKI outcome labels

## Location and contract

`src/preprocessing/inputsModel/` contains `config.py`, `labels.py`, `builder.py` and `run.py`. The default patient-level stage reads the **existing extracted phase CSVs** and creates one row per original `patient_id`. A selected feature is named `phase/parameter_id`, e.g. `preoperative/bmi` or `intraoperative/heart_rate`. The parameter must exist in the extraction catalog.

The patient-level output is `results/inputsModel/patients_labeled.csv` with `patient_id`, configured feature columns, and `aki_label`, `aki_stage`, `label_status`, `label_reason`, and reviewed `aki_evidence` metadata. An unlabeled run writes `patients_unlabeled.csv` with the same feature columns and no target. `summary.json` records patient counts, missing feature counts, label counts, and the selected postoperative mode. When operation-scoped outcomes exist, `operation_labels.csv` keeps one row per patient-operation with each operation's result, status, reason, label source, mode, and highest observed stage; patient-only adjudications are never broadcast into it.

For `[labels] postoperative_mode = each`, set extraction `[settings] operation_mode = independent` and `[settings] postoperative_mode = each`. The builder emits separate files under `results/inputsModel/operations/operation_NNN/`, each containing at most one row per original patient for that operation. `operation_labels.csv` keeps outcomes keyed by `(patient_id, operation_id)`. No combined/pooled multi-operation training matrix is created. Patients without the selected operation are excluded from that operation's table; preoperative features in each view remain the original pre-first-operation history.

## Configuration

Copy `config/inputsModel.example.ini` to `config/inputsModel.ini`. `[paths]` identifies the extracted CSV directory, `config/parameters.ini`, the adjudicated label CSV and output directory. `[features] parameter_ids` lists exact `phase/parameter_id` columns. `[features] aggregation` supports `patient_mean`, `patient_median`, `patient_min`, `patient_max`, `patient_first`, and `patient_last`. Categorical fields use the first or last nonempty observation, rather than a numeric mean. `cutoff_minutes` is optional; when set, intraoperative observations later than that elapsed minute are excluded, and postoperative predictors are prohibited.

For `postoperative_mode = each`, the cutoff is measured from each selected operation's `operation_start_minutes` in its `operations.csv` view. Other patient-level modes use the shared extraction timeline. A missing operation start makes a configured per-operation cutoff invalid rather than silently treating all observations as beyond the cutoff.

`[labels] postoperative_mode` supports `last` (default), `each`, and `combined`; this selection occurs only after independent operation windows have been assessed. `each` requires independent extraction views with matching extraction `postoperative_mode = each` and, for external, override, or consensus sources, an external CSV with `operation_id`.

## Label protocol

`data/labels/aki_labels.csv` has `patient_id,aki_label` for patient-level outcomes and may also provide `aki_stage` and reviewed `aki_evidence`. In binary mode: `-1` means **No AKI**; `+1` or `1` means **AKI**; an empty field means **unknown/not adjudicated**. Alternatively `kind = kdigo_stage` interprets clinically adjudicated `0,1,2,3` as binary `-1,+1,+1,+1`; `aki_stage` retains the ordinal stage for that source. A binary adjudication is not converted into an ordinal stage.

Labels can be externally adjudicated or provisionally derived from extracted creatinine, depending on `[labels] source`. See [AKI labeling protocol](aki-labeling-protocol.md). For the intended postoperative 72-hour endpoint, a clinician-approved KDIGO/neonatal protocol must establish baseline creatinine, urine-output criteria, assessment window, data sufficiency and stage. Missing postoperative measurements do not imply stage 0. Operation labels require explicit `(patient_id, operation_id)` keys and are kept in a sidecar, not treated as new independent patients. Patient-only labels are never broadcast across operations. A binary-positive value is never substituted for ordinal stage 1.

## Reviewed AKI-evidence metadata and filtering

`aki_evidence` is supplied as reviewed patient-level metadata in the label CSV. Accepted non-unknown tags are `scr`, `urine_output`, `either`, and `both`; matching trims whitespace and ignores case. Empty values and `unknown`, `undetermined`, `na`, `n/a`, `none`, `null`, `?`, or `nan` map to `unknown`. A patient without a reviewed row becomes `unknown`; conflicting tags for the same patient and any other nonempty tag are rejected. The builder does not infer a tag from measurement presence, missingness, field names, or other raw observations; the tag does not itself establish clinical adequacy.

Model training accepts an opt-in `--evidence-filter` (XML `evidenceFilter`) with default `all`. `all` keeps all evidence tags, including `unknown`. Other filters use explicit tag matching: `scr` keeps `scr` and `both`; `urine_output` keeps `urine_output` and `both`; `either` keeps all four known tags; `both` keeps only `both`. Filtering occurs before the train/validation split; unknown evidence is excluded by each non-`all` filter. `aki_evidence` is metadata and cannot be selected as a predictor. Training outputs record the filter and evidence-exclusion count.

Each trained model writes `cohort_summary.json`, grouped separately by binary label and ordinal stage; only groups present in the input are listed. It summarizes the original labeled matrix before evidence filtering and splitting, with numeric summaries (mean, median, sample standard deviation, min/max, Q1/Q3 and IQR), categorical counts, and missingness. A feature is summarized as numeric only when every observed value parses as a finite number; otherwise it is categorical. No units or clinical meanings are inferred. Quartiles use linear interpolation on sorted observed values; missingness percentages use all patients in the target group, while categorical percentages use observed values. Identifier-like feature names are omitted, including snake_case and camelCase aliases such as `patient_id`, `patientName`, and `medicalRecordNumber`; categorical values in cells with fewer than five observations are suppressed as a group, fields with over twenty categories are suppressed, and numeric statistics are suppressed when fewer than five values are observed. The JSON contains no patient IDs or row-level records. This is aggregate reporting with simple suppression, not a formal de-identification guarantee; review it under the applicable data-governance policy before sharing.

## Feature availability and leakage

Preoperative predictions should use only preoperative variables. End-of-operation predictions may include intraoperative summaries, including duration if both boundaries are known. Postoperative creatinine used to construct the AKI outcome must never be included as a predictor. The `cutoff_minutes` setting is a basic temporal filter; it does not reconstruct reporting/availability timestamps. For prospective sequential studies, enforce acquisition and availability time separately.

## Data quality

The builder does not silently fill missing features. Empty feature cells remain empty in the matrix. During training, median imputation for numeric fields and a missing-category indicator are learned from the **training split only**. Unseen categorical values encode as no known category; do not treat this as clinically equivalent to a known reference category.
