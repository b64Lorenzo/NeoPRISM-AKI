# Synthetic AKI-label examples

**All IDs, times, labels, tags, and evidence in this folder are fabricated.** These files demonstrate software input/output semantics only; they are not clinical records, clinical adjudications, or a validated labeling protocol. They contain no feature measurements and are not a model-training dataset.

## External AKI label formats

Choose **one** label file/configuration at a time. Both are patient-level examples and use `postoperative_mode = last` (one selected/final operation per patient).

Put the following settings in the **input-builder INI**, not the classifier INI. Its CLI default is `config/inputsModel.ini`; `config/inputsModel.example.ini` is the base template and `config/inputsModel.external.example.ini` is the checked-in external-label variant. The `config/inputsModel.each.example.ini` and `config/inputsModel.consensus.example.ini` files illustrate other modes. Preserve local settings when choosing or copying a template.

Example excerpt for **`config/inputsModel.ini`**:

```ini
[paths]
labels_csv = examples/aki-labels/external-binary-labels.csv

[labels]
source = external
kind = binary
column = aki_label
postoperative_mode = last
```

To use the ordinal example instead, change the same input-builder INI (`config/inputsModel.ini`):

```ini
[paths]
labels_csv = examples/aki-labels/external-kdigo-stages.csv

[labels]
source = external
kind = kdigo_stage
column = aki_stage
postoperative_mode = last
```

Merge the relevant snippet into your input-builder INI; retain its required `[paths]` and `[features]` settings. For a standard checkout, relative paths resolve from the INI's parent directory's parent (the repository root for `config/inputsModel.ini`). `config/parameters.ini` controls extraction settings such as `[settings] operation_mode` and `postoperative_mode`; it does not hold the model-input label or mortality settings. The patient-only label files are not suitable for `postoperative_mode = each`; that mode requires one external label row per operation, with an `operation_id` matching `operations.csv`.

| Synthetic ID | Binary file | Expected `B_i` / `aki_label` | Stage file | Expected `aki_stage` |
|---|---:|---|---:|---|
| `synthetic_001` | `+1` | `1` / `+1` (AKI) | `2` | `2` (AKI) |
| `synthetic_002` | `-1` | `0` / `-1` (No AKI) | `0` | `0` (No AKI) |
| `synthetic_003` | blank | unknown / blank | `3` | `3` (AKI) |
| `synthetic_004` | blank | unknown / blank | blank | unknown / blank |
| `synthetic_005` | blank | unknown / blank | blank | unknown / blank |

A supplied stage of `0` maps to no AKI; stages `1`–`3` map to AKI. A binary positive label does **not** invent a stage, so `aki_stage` stays blank for the binary file. Blank labels mean unknown, not No AKI. `aki_evidence` is a separate, fabricated review tag; it does not establish evidence adequacy by itself.

## How `mortality_window_hours` works

`[outcomes] mortality_window_hours` is an optional, positive, finite number of hours. It has **no default**; without it, `D_i` and `mortality_label` remain unknown even if death/survival evidence is present. It belongs in the input-builder INI's `[outcomes]` section (`config/inputsModel.ini` by default), alongside `evidence_csv`. It is not a setting in `config/parameters.ini` or `config/models.example.ini`. The renal setting `[clinical_aki] window_hours` is separate and also belongs in the same input-builder INI; it does not change mortality labeling.

The example `operations.csv` gives each synthetic episode an operation start at minute `600` and end at minute `660` on the shared extraction clock. Configure the input-builder INI, **`config/inputsModel.ini`** (or the matching template copy):

```ini
# File: config/inputsModel.ini (excerpt)
[outcomes]
mortality_window_hours = 24
evidence_csv = examples/aki-labels/reviewed-outcome-evidence.csv
```

The ascertainment deadline is `operation_end + 24 × 60 = 2100` minutes. A verified death in the **inclusive** interval `[operation_start, deadline]` gives `D_i = 1`. Otherwise, `D_i = 0` requires reviewed survival through the deadline; shorter/absent follow-up leaves `D_i` unknown.

| ID | Evidence in the synthetic CSV | `D_i` | `mortality_label` | Why |
|---|---|---:|---:|---|
| `synthetic_001` | Verified death at minute `700` | `1` | `+1` | Inside the interval |
| `synthetic_002` | Survival verified through `2100` | `0` | `-1` | Verified through the deadline |
| `synthetic_003` | Death at `2200`; survival verified through `2100` | `0` | `-1` | Death occurred after the configured horizon |
| `synthetic_004` | Survival verified only through `2099` | unknown | blank | Follow-up stops before the deadline |
| `synthetic_005` | Verified death exactly at `2100` | `1` | `+1` | The deadline is inclusive |

`termination = live` in the evidence file means the operation was completed without intraoperative death; it does **not** assert survival through the postoperative mortality deadline. That separate assertion is represented by `survival_verified_through_minutes`. Evidence rows must match a patient/operation in authoritative operation metadata and include provenance. A configured horizon with no evidence still yields unknown mortality.

`G_i` is derived independently: it is `0` if either AKI or mortality is established, `1` only if both are `0`, and otherwise unknown. Thus `synthetic_005` has an unknown AKI label but a known unfavourable label from mortality. The signed target columns map bits `0 → -1`, `1 → +1`; unknown stays blank.

## Feature-column error

`ValueError: Feature columns are missing from the matrix` means the model was asked to select one or more feature names that are not exact column names in the matrix header. It is a schema/name mismatch, **not an AKI-label or mortality-window error**. The reader now includes the missing names in the exception. The columns to build are configured by comma-separated `[features] parameter_ids` in the input-builder INI (`config/inputsModel.ini` by default). At training time, selected predictors are passed with the model CLI's `--features` option; they are not entries in `config/models.example.ini`.

For example, if the header is:

```csv
patient_id,preoperative/age,preoperative/sex,aki_label
```

then selecting `preoperative/age preoperative/bmi` will fail because `preoperative/bmi` is absent. Print just the header (no data rows) to compare names:

```bash
python -c "import csv,sys; print(next(csv.reader(open(sys.argv[1], newline='', encoding='utf-8-sig'))))" path/to/patients_labeled.csv
```

Pass exact header names to the model's `--features` option, or correct/regenerate the matrix using the intended feature configuration. The input-builder `[features] parameter_ids` setting is comma-separated (for example `preoperative/age, preoperative/sex`); model `--features` values are separate arguments. If you share the exact header and requested feature list, the absent name can be identified without inspecting patient rows.
