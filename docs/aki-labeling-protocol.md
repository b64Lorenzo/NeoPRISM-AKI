# Configurable AKI labeling — neonatal KDIGO research protocol

## Source and interpretation

Zappitelli M et al., *Developing a neonatal acute kidney injury research definition: a report from the NIDDK neonatal AKI workshop*, Pediatric Research 82 (2017), 569–573, doi:10.1038/pr.2017.136, Table 1, p. 571. This paper **discusses proposed research modifications**, not a fully validated postoperative 72-hour algorithm. The example 72-hour window is a project-specific choice, not a time window prescribed by this paper.

The serum-creatinine thresholds implemented in `clinical_labels.py` are:

| Stage | Research serum-creatinine criterion |
|---|---|
| 0 | No threshold met in observed values (creatinine-only provisional negative) |
| 1 | At least 1.5 times baseline, or at least 0.3 mg/dL increase within 48h between *timed postoperative samples* |
| 2 | At least 2 times baseline |
| 3 | At least 3 times baseline, or at least 2.5 mg/dL for `neonatal_2017` profile |

The `kdigo_2012` profile uses 4.0 mg/dL instead of 2.5 mg/dL for the absolute stage-3 cutoff. The standard 7-day ratio and 48-hour absolute-change criteria are evaluated only within the configured observation window. The algorithm does **not** infer the 48-hour change from an undated preoperative sample.

**Not implemented as automatic criteria:** urine-output stages, anuria, renal replacement therapy, gestational-age-dependent adjustments, maternal creatinine considerations, and reliable assessment of observation completeness. These require validated longitudinal urine volume/weight and coverage data or external adjudication. Use `source = external` with `kind = kdigo_stage` to incorporate these criteria, or `external_override` if you explicitly accept creatinine-only fallback. Do not interpret provisional negatives as verified No AKI.

## Strategies

- `source = creatinine`: automatically derive a provisional stage from extracted `kreatinine` values. Does not need `data/labels/aki_labels.csv`.
- `source = external`: read a reviewed CSV with `patient_id,aki_label` (`kind=binary`) or `patient_id,aki_stage` (`kind=kdigo_stage`).
- `source = external_override`: use a nonempty reviewed label if present; otherwise use the creatinine-derived stage.
- `source = consensus`: accept a label only if the external label and creatinine-derived binary result agree. This is a *selection strategy*, not an independent clinical consensus panel.

`[labels] postoperative_mode` selects `last`, `each`, or `combined` after operation-specific evidence has been assessed. `last` selects the last detected operation and does not fall back when its assessment is unknown. `each` returns operation-keyed outcomes and requires an external `operation_id` column for external, override, or consensus sources. `combined` takes the highest separately assessed ordinal stage; missing required evidence keeps combined severity unknown unless a known stage 3 establishes the maximum. Binary classification is aggregated separately: it is determined when every operation has a binary label, or positive when stage 3 establishes the maximum; otherwise it remains unknown. Whenever operation-scoped outcomes are available, `operation_labels.csv` retains one row per patient-operation with its label, status, reason, selected mode, and highest observed stage.

An operation-aware external source uses `(patient_id, operation_id)` keys, for example:

```csv
patient_id,operation_id,aki_stage
ref_001,1,2
ref_001,2,0
```

`operation_id` must exist in the authoritative `operations.csv`; duplicate patient/operation keys are rejected. Patient-only adjudications remain patient-level and are never copied to operations. Binary adjudications (`kind = binary`) have no ordinal `aki_stage`; a positive binary label is not converted into stage 1 or used in severity maxima.

### Example INI

```ini
[paths]
input_directory = results/parameters
parameter_config = config/parameters.ini
labels_csv = data/labels/aki_labels.csv
output_directory = results/inputsModel

[features]
parameter_ids = preoperative/age, preoperative/sex, preoperative/bmi
aggregation = patient_mean
cutoff_minutes =

[labels]
source = creatinine
kind = binary
column = aki_label
postoperative_mode = last

[clinical_aki]
creatinine_parameter_id = kreatinine
creatinine_unit = umol/L
baseline_strategy = preoperative_last
window_hours = 72
threshold_profile = neonatal_2017
include_intraoperative_baseline = false
```

Use `preoperative_min` for the minimum timed preoperative creatinine; `preoperative_last` for the latest; `previous_lowest` uses the lowest earlier postoperative measurement (and preoperative baseline) for relative changes. All require a valid preoperative baseline in this implementation. **Baseline strategy should be chosen prospectively and justified by neonatal age and physiology.**

`operations.csv` is authoritative for operation IDs and per-operation starts, ends, and postoperative caps. For each operation, postoperative creatinine samples are evaluated from its operation end through the configured horizon, but before its exclusive postoperative cap (explicit cap, known admission end, or next operation start). Without a completed operation end, a valid baseline, or postoperative samples in that operation's window, its label is **unknown**, never automatically stage 0 or No AKI.

## Output

For `last` or `combined`, `results/inputsModel/patients_labeled.csv` retains one row per patient, the selected features, and `aki_label`, `aki_stage`, `label_status`, and `label_reason`. Whenever operation-scoped outcomes are available, `results/inputsModel/operation_labels.csv` retains one row per `(patient_id, operation_id)`, including each operation's binary/stage label, status, reason, label source, selected postoperative mode, and highest observed stage. Patient-only adjudications are not copied into this sidecar.

With `postoperative_mode = each`, set extraction to `[settings] operation_mode = independent` and `[settings] postoperative_mode = each`. The builder writes one patient-row table per operation under `results/inputsModel/operations/operation_NNN/`; it intentionally does not create one pooled patient table across operations. The same sidecar accompanies these per-operation tables when operation outcomes are available.

The Rosenblatt trainer excludes these metadata columns from predictors; only configured phase/parameter feature columns are used. **Do not include postoperative creatinine as a predictor of postoperative creatinine-defined AKI.**

## Commands

```powershell
uv run python -m src.cli parameters-extraction --input data/example.csv --config config/parameters.ini --output-dir results/parameters
uv run python -m src.cli inputs-model --config config/inputsModel.example.ini
uv run python -m src.cli inputs-model --config config/inputsModel.each.example.ini
uv run python -m pytest -q tests src/models/rosenblatt_perceptron/tests src/tests
```

The `each` configuration writes only per-operation tables; it does not produce the pooled `patients_labeled.csv` path accepted by a single patient-level training invocation.

If your extracted dataset lacks `kreatinine`, add the appropriate source field to `config/parameters.ini` and rerun extraction. If the parameter is named differently, set `creatinine_parameter_id` accordingly. If the source units differ, use a supported unit (`umol/L` or `mg/dL`) and verify the conversion against the raw dataset. **The module does not inspect per-row units:** the configuration must match the extracted values.

### Clinical validation checklist

Verify age/population suitability, unit correctness, timing and sample coverage, baseline selection, neonatal stage-3 cutoff, RRT/urine-output completeness, repeat operations, and the distinction between an observed negative and a fully adjudicated negative. Use external clinician-reviewed labels for primary clinical evaluation.
