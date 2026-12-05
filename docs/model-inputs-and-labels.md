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

Copy [the example INI](../config/inputsModel.example.ini), preserve local files, and set:

| Section | Required decisions |
|---|---|
| `[paths]` | `input_directory`, `parameter_config`, `labels_csv` when used, `output_directory` |
| `[features]` | Exact catalog `phase/parameter_id` names, `aggregation`, optional `cutoff_minutes` |
| `[labels]` | `source`, `kind`, `column`, `postoperative_mode` |
| `[clinical_aki]` | Explicit creatinine mappings, units, renal window, threshold profile and baseline when a creatinine-based source is enabled; [protocol](aki-labeling-protocol.md) |
| `[outcomes]` | Optional `mortality_window_hours` (no default) and operation-keyed `evidence_csv` for reviewed follow-up/death evidence |

Input-builder relative paths resolve from the INI's **parent's parent**, not XML or arbitrary cwd. Review paths when relocating an INI.

```bash
uv run python -m src.cli inputs-model --config path/to/inputsModel.ini
uv run python -m src.cli inputs-model --config path/to/inputsModel.ini --unlabeled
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

## Reviewed modality filter

`aki_evidence` in the label CSV is reviewed metadata: `scr`, `urine_output`, `either`, `both`; matching trims/case-folds. Empty/`unknown`/`undetermined`/`na`/`n/a`/`none`/`null`/`?`/`nan` map to unknown. Missing rows stay unknown; conflicting patient tags or other nonempty tags fail. No raw-data inference and no adequacy guarantee.

Training `--evidence-filter` (XML `evidenceFilter`) applies **before splitting**: `all` includes unknown; `scr` keeps scr/both; `urine_output` keeps urine_output/both; `either` keeps all four known tags; `both` keeps only both. Outputs record filter/exclusion counts. This AKI-modality filter is opt-in, not mortality ascertainment.

Frozen training transforms and privacy-aware aggregate reporting are described once in [classification](classification-models.md).
