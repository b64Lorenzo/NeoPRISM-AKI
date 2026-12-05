# Model inputs and labels

`src/preprocessing/inputsModel/` aggregates **existing extraction CSVs**, not raw clinical files. It does not fit preprocessing statistics or models.

```mermaid
flowchart LR
  X[Extracted phase rows / operation index] --> F[Available phase/parameter features]
  X --> O[Independent operation assessments]
  E[Reviewed labels / evidence] --> O
  F --> B[Patient or selected-operation matrix]
  O --> B
  O --> S[Operation-keyed sidecar]
```

## Configure and build

The input builder's runtime configuration defaults to `config/inputsModel.ini` (`inputs-model --config`). Copy [the checked-in template](../config/inputsModel.example.ini) to that path or pass another input-builder INI explicitly. Preserve any existing local INI rather than overwriting it.

| Purpose | INI file and settings |
|---|---|
| Extracted phase/operation layout | `config/parameters.ini`, `[settings]`; template: `config/parameters.example.ini`. `inputsModel.ini` points to it with `[paths] parameter_config`. |
| Matrix paths, feature columns, AKI-label source, creatinine assumptions, and mortality horizon/evidence | Input-builder INI: default `config/inputsModel.ini`; templates: `config/inputsModel.example.ini`, `config/inputsModel.external.example.ini`, `config/inputsModel.each.example.ini`, and `config/inputsModel.consensus.example.ini`. These settings live in `[paths]`, `[features]`, `[labels]`, `[clinical_aki]`, and `[outcomes]`. |
| Classifier architecture, training parameters, and Ray resources | The model INI named by the training command's `--config`; example: `config/models.example.ini`. This file does not configure matrix features, labels, or outcomes. Exact predictors and target are selected with CLI options such as `--features` and `--target-column`. |

For `postoperative_mode = each`, configure the extraction side in `config/parameters.ini` (`[settings] operation_mode = independent` and `postoperative_mode = each`) and the label side in the input-builder INI (`[labels] postoperative_mode = each`). They control different stages and must agree. Merge these keys into the existing sections in the named files; do not duplicate a section:

```ini
; File: config/parameters.ini
[settings]
operation_mode = independent
postoperative_mode = each
```

```ini
; File: config/inputsModel.ini
[labels]
postoperative_mode = each
```

Example excerpt for **`config/inputsModel.ini`** (merge into the template; keep the other required path settings):

```ini
[paths]
labels_csv = examples/aki-labels/external-binary-labels.csv

[features]
parameter_ids = preoperative/age, preoperative/bmi
aggregation = patient_mean

[labels]
source = external
kind = binary
column = aki_label
postoperative_mode = last

[outcomes]
mortality_window_hours = 24
evidence_csv = examples/aki-labels/reviewed-outcome-evidence.csv
```

The label and evidence paths above refer to fabricated examples only; use reviewed project evidence for real work. Relative input-builder paths resolve from the INI's **parent's parent**, not XML or arbitrary cwd. Review paths when relocating an INI.

```bash
uv run python -m src.cli inputs-model --config config/inputsModel.ini
uv run python -m src.cli inputs-model --config config/inputsModel.ini --unlabeled
```

Numeric aggregation: `patient_mean|patient_median|patient_min|patient_max|patient_first|patient_last`. Categorical values use first nonempty, or last nonempty for `patient_last`. Empty feature cells remain empty; the builder never silently imputes.

## Prediction time and analysis unit

- Canonical `preoperative/` can contain original before-first-operation history (blank `operation_id`) and later local-preoperative rows after confirmed transitions (the following operation's ID). Patient-level features intended to be available before operation 1 should use extractor `views/combined`; pointed at the canonical root, this builder aggregates every matching row and does not filter later local-preoperative intervals.
- With `postoperative_mode=each`, the builder reads operation views: each matrix uses that operation's local-preoperative rows; operation 1 may also include before-first-operation history. Keep patient IDs and do not pool episode matrices without a patient-grouped split.
- `cutoff_minutes` is finite/nonnegative. Patient-level modes use the common extraction clock; `each` measures elapsed minutes from the selected operation start. Missing indexed start invalidates a configured cutoff.
- Cutoffs remove later/untimed intraoperative observations, but timestamps do not establish result availability. For preoperative prediction, exclude intraoperative features; operation duration is available only after complete boundaries are known. Untimed duration cannot establish early availability.
- **Matrix:** `patient_id` + requested predictors +, when labeled, recorded `B_i`/`D_i`/`G_i`, signed labels, ordinal `aki_stage`, target status/reason fields and `aki_evidence`. Unknown target values are blank; raw bits are not model targets. In `each`, operation IDs and reviewed episode evidence stay in `operation_labels.csv`.
- **Leakage guard:** the input builder blocks the mapped AKI-defining creatinine feature and rejects `postoperative/` features whether or not a cutoff is configured. Model-training/prediction readers and the XML registry additionally reject recognized outcome/assessment names, even if explicitly selected. These guards are name-based: custom aliases or arbitrary outcome/follow-up metadata may pass. Select only prediction-time-available predictors.

## Matrices and selection

| Mode / artifact | Contract |
|---|---|
| `last` (default) / `combined` | `patients_labeled.csv`: one original patient per row; final operation or explicit combination of separately assessed results |
| `each` | Extraction must use `operation_mode=independent`, `postoperative_mode=each`; matrices under `operations/operation_NNN/`, no pooled matrix |
| `--unlabeled` | `patients_unlabeled.csv`: same feature schema, no clinical targets |
| `operation_labels.csv` | All episode targets and reviewed evidence keyed by patient/operation; patient-only adjudications are never copied to episodes |
| `summary.json` | Disclosure-controlled AKI counts and missingness, plus selected mode |

When switching between `each` and pooled modes, or between labeled and unlabeled builds, the builder refuses to proceed if patient-level tables from the prior mode remain. Move those tables aside or use a fresh output directory; the builder does not silently delete patient-level data.

`summary.json` applies five-count suppression. In `last`/`combined`, patient totals are null below five; mutually exclusive target counts are withheld together when any category is below five, and missingness cells are shown only when the population is safe and both missing and observed counts meet the threshold. In `each`, all population, missingness and outcome counts are withheld when multiple operation groups are emitted, because their overlap can reveal a small intersection even when each group has at least five patients. With one operation group, the usual five-count and complementary-cell rules apply. A JSON `null` means suppressed, not zero. The patient matrices and operation-label sidecar remain row-level data; this summary is not de-identification.

Labeled matrices include recorded `B_i`/`D_i`/`G_i`, signed `aki_label`/`mortality_label`/`favourable_label`, ordinal `aki_stage`, target status/reason fields and the `aki_evidence` tag; unknowns stay blank. All four signed/ordinal labels are supported `target_column` values. Raw bits and assessment metadata are **not** targets. Operation-keyed review evidence remains in `operation_labels.csv`. Binary AKI positivity does not establish an ordinal stage. See [outcome semantics](aki-labeling-protocol.md).

| `[labels].source` | Behaviour |
|---|---|
| `external` | Uses the configured AKI label; binary `-1`, `+1`/`1`, `no`/`yes` (including `No AKI`/`Yes AKI`), blank unknown; ordinal `0`–`3` |
| `creatinine` | Derives provisional creatinine-only AKI labels using explicit `[clinical_aki]` assumptions |
| `external_override` | Nonempty external AKI bit wins; otherwise use the creatinine result |
| `consensus` | Keeps matching external/creatinine binary bits; discordant or missing values stay unknown. This is a software selection rule, not independent clinical review |

`each` requires independent extraction views and operation-keyed external/override/consensus AKI labels. Operation IDs must match `operations.csv`; patient-only labels are never copied to episodes. `D_i` comes from reviewed vital-status evidence plus explicit `mortality_window_hours` (no default), not from the external AKI CSV. `G_i` follows both bits: `0` if either is `1`, `1` only if both are `0`, otherwise unknown.

## Feature-column troubleshooting

`ValueError: Feature columns are missing from the matrix` means an explicitly selected feature name is not an exact column in the matrix header. The model reader now reports the missing name(s). This is a matrix/configuration mismatch, not an AKI-label or mortality-outcome error. Common checks are spelling/case, the `phase/parameter_id` prefix, whether the matrix was built from the intended `[features] parameter_ids` in the input-builder INI, and whether the selected column exists in that particular matrix.

Inspect only the header (no patient rows) and compare it with the requested model features:

```bash
uv run python -c "import csv,sys; print(next(csv.reader(open(sys.argv[1], newline='', encoding='utf-8-sig'))))" results/inputsModel/patients_labeled.csv
```

For example, if the header contains `preoperative/age` and `preoperative/bmi`, select those exact names. `[features] parameter_ids` in `config/inputsModel.ini` is comma-separated; model `--features` values are separate CLI arguments and do **not** go in `config/models.example.ini`:

```bash
uv run python -m src.cli mlp-train --config config/models.example.ini --input results/inputsModel/patients_labeled.csv --features preoperative/age preoperative/bmi
```

If a desired feature is absent, use the matching extraction/configuration and rebuild the matrix rather than adding a placeholder column. Identifying the specific mismatch requires the matrix header and selected feature list. See the [synthetic AKI examples](../examples/aki-labels/README.md) for label and mortality-window examples.

## Reviewed modality filter

`aki_evidence` in the label CSV is reviewed metadata: `scr`, `urine_output`, `either`, `both`; matching trims/case-folds. Empty/`unknown`/`undetermined`/`na`/`n/a`/`none`/`null`/`?`/`nan` map to unknown. Missing rows stay unknown; conflicting patient tags or other nonempty tags fail. No raw-data inference and no adequacy guarantee.

Training `--evidence-filter` (XML `evidenceFilter`) applies **before splitting**: `all` includes unknown; `scr` keeps scr/both; `urine_output` keeps urine_output/both; `either` keeps all four known tags; `both` keeps only both. Outputs record filter/exclusion counts. This AKI-modality filter is opt-in, not mortality ascertainment.

Frozen training transforms and privacy-aware aggregate reporting are described once in [classification](classification-models.md).
