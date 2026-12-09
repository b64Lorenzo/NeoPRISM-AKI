# 2 · Inputs & outcomes

[Overview](../README.md) → [Preprocessing](preprocessing.md) → **Define the study** → [Modeling](modeling.md)

The input builder aggregates existing extraction files; it does not reread raw clinical CSVs, fit cohort transforms or train classifiers. Define the analysis unit, prediction landmark and outcome evidence **before** choosing features.

```mermaid
flowchart LR
  E["Extracted phase rows + operations.csv"] --> F["Prediction-time feature aggregation"]
  L["External AKI labels"] --> A["Operation assessments"]
  R["Reviewed outcome evidence"] --> A
  E --> A
  F --> M["Patient / selected-operation matrix"]
  A --> M
  A --> S["operation_labels.csv audit sidecar"]
  M --> T["Target-specific patient split"]
```

## Build and configuration ownership

The default runtime file is `config/inputsModel.ini`. Copy/merge a suitable template without overwriting existing settings:

| Template | Purpose |
|---|---|
| [`inputsModel.example.ini`](../config/inputsModel.example.ini) | Base creatinine-derived binary setup |
| [`inputsModel.external.example.ini`](../config/inputsModel.external.example.ini) | External labels |
| [`inputsModel.each.example.ini`](../config/inputsModel.each.example.ini) | Operation-keyed stage labels |
| [`inputsModel.consensus.example.ini`](../config/inputsModel.consensus.example.ini) | External/creatinine agreement rule |

```bash
uv run python -m src.cli inputs-model --config config/inputsModel.ini
uv run python -m src.cli inputs-model --config config/inputsModel.ini --unlabeled
```

These are **alternative builds**, not commands to run consecutively into the same output directory. Switching labeled/unlabeled or pooled/`each` mode is refused while conflicting patient tables remain. Use separate fresh destinations or explicitly move old artifacts aside.

| Runtime file / section | Owns |
|---|---|
| `config/parameters.ini` · `[settings]`, `[parameter.*]` | Extraction modes, source mappings and catalog |
| `config/inputsModel.ini` · `[paths]` | Extracted input, parameter INI, external labels and output destination |
| Same file · `[features]` | Available matrix columns, aggregation and optional cutoff |
| Same file · `[labels]`, `[clinical_aki]`, `[outcomes]` | Source/kind, renal assumptions and independently reviewed vital evidence |
| Model CLI / XML | Exact ordered feature subset, selected target and split |
| Model INI | Architecture/training/Ray — **not** feature names or clinical labeling |

Input-builder path values resolve from the INI's **parent's parent** (repository root for `config/inputsModel.ini`), not necessarily the working directory. XML does not change that rule. The parameter INI defines which selected IDs exist.

## Optional paired-creatinine training cohort

To require both preoperative and postoperative creatinine for labeled training data, merge this setting into the **input-builder INI referenced by your CLI/XML**, not the model INI:

```ini
[clinical_aki]
require_pre_post_creatinine = true
```

The default is `false`, preserving existing cohorts. It applies to `labels.source = creatinine`, `external_override` or `consensus`; external-only labeling rejects this option. Keep the existing explicit parameter ID, units, baseline strategy and threshold settings. If XML points to `inputsModel.example.ini`, that is the file to configure; changing a different local INI has no effect.

A row qualifies only with **at least one finite, positive, correctly unit-matched and timed observation in each required phase of the selected operation**:

- Preoperative: the indexed operation's eligible local preoperative reference scope. Intraoperative reference inclusion cannot substitute for a genuinely preoperative measurement.
- Postoperative: the same existing renal observation window used by the assessor, including its horizon/follow-up endpoints and exclusive transition/cap/death limits. A measurement elsewhere in the patient's course is insufficient.
- `last`: require the final indexed operation's pair, never fall back earlier. `each`: filter each operation table independently. `combined`: every indexed operation must qualify; episodes are not silently removed from the combined endpoint.

This controls **labeled matrix rows**, before any classifier splits or fits transforms. It therefore restricts both training and validation population. It does not change outcome labels/thresholds, require every predictor to be complete, or add postoperative values/eligibility metadata as predictors. Targets can still be unknown when strict evidence is insufficient. `--unlabeled` deliberately skips the requirement, so inference never needs future measurements.

Rebuild into a reviewed fresh destination before training; existing matrices do not acquire the requirement automatically. All model families then consume that filtered matrix unchanged. `summary.json` adds `cohort_filter` with `rule = pre_post_creatinine`, `input_rows`, `included_rows` and `excluded_rows`. In `each`, the same counts appear per operation and the top-level totals count episodes, not unique people. Empty eligible cohorts produce header-only matrices and zero included counts; training still requires its usual class/sample minimums. Episode sidecars retain all original scoped outcomes, including excluded rows, for audit.

**Study limitation:** requiring postoperative measurements conditions inclusion on observed follow-up and can introduce selection/survivorship bias. Availability is not adequate negative follow-up, clinical adjudication or proof of generalization to patients without those measurements. Counts and sidecars remain sensitive.

## Prediction time and feature availability

`[features] parameter_ids` is comma-separated exact `phase/parameter_id` names. Numeric aggregations: `patient_mean`, `patient_median`, `patient_min`, `patient_max`, `patient_first`, `patient_last`. Categorical values use first nonempty, or last nonempty for `patient_last`; missing cells stay empty until training-only transforms.

- Canonical preoperative files can include later local-preoperative intervals. Pointing at the canonical root does **not** remove them automatically. For a before-first-operation prediction, select a reviewed view containing only eligible history; the combined view retains before-first-operation preoperative history. That view omits later local-preoperative reference rows: do not assume it also preserves complete later-operation creatinine assessment. Review predictor selection and outcome evidence separately.
- `cutoff_minutes` must be finite/nonnegative and limits **intraoperative** observations: common-clock minutes in a pooled build, elapsed minutes from each indexed operation start in `each` mode. Untimed intraoperative observations are excluded when a cutoff is set; `each` rejects unknown operation starts. This is not a general preoperative/result-availability filter.
- A laboratory timestamp does not prove its result was available at prediction time. Operation duration is available only after complete bounds; do not use intraoperative summaries for preoperative prediction.
- The input builder rejects `postoperative/` features. Model/XML guards also reject recognized outcome/assessment names. These are name-based checks: custom aliases or arbitrary follow-up metadata may pass. Review every selected feature; a preoperative measurement of the configured creatinine parameter is not automatically rejected by the builder.

### Repeated-operation builds

For `each`, align settings in **both** runtime files, then re-extract:

```ini
; File: config/parameters.ini (merge into existing [settings])
[settings]
operation_mode = independent
postoperative_mode = each
```

```ini
; File: config/inputsModel.ini (merge into existing [labels])
[labels]
postoperative_mode = each
```

The builder needs `views/operations/operation_NNN/` and matching metadata. Operation 1 may use before-first-operation history; later operations use local preoperative scope. Output matrices are under `operations/operation_NNN/`, with **no pooled matrix**. Patient-level external labels cannot be broadcast: use `operation_id` matching `operations.csv`. Repeated episodes are repeated observations of the same people; the built-in patient-matrix workflow is not a pooled episode study design.

For `last`/`combined`, `patients_labeled.csv` has one patient row; `--unlabeled` writes the same feature schema without targets. `operation_labels.csv` retains episode targets/evidence when available; `summary.json` reports exact build counts and missingness. Counts include small cells and are not de-identification.

## Targets and coding

| Recorded quantity | Signed model target | Meaning |
|---|---|---|
| `B_i ∈ {0,1,unknown}` | `aki_label ∈ {-1,+1,blank}` | Renal occurrence; `0→-1`, `1→+1` |
| `D_i ∈ {0,1,unknown}` | `mortality_label ∈ {-1,+1,blank}` | Death in explicitly configured interval |
| `G_i ∈ {0,1,unknown}` | `favourable_label ∈ {-1,+1,blank}` | Survival without postoperative AKI under configured windows; `+1` is favourable |
| Maximum stage when ascertainable | `aki_stage ∈ {0,1,2,3,blank}` | Separate ordinal target, not inferred from a binary positive |

Unknown means insufficient evidence, **not** a third outcome class or No AKI. `G_i=0` if either adverse bit is 1; `G_i=1` only if both are 0; otherwise unknown. It does not mean absence of every surgical complication.

### AKI label source

| `[labels] source` | Resolution |
|---|---|
| `external` | Explicitly mapped signed binary or ordinal AKI labels, treated as supplied adjudications |
| `creatinine` | Configured creatinine-only rules below |
| `external_override` | Known external AKI value wins; otherwise use creatinine |
| `consensus` | Matching external/creatinine bits retained; missing/discordant bits stay unknown. This is a selection rule, not clinical review |

`[labels] kind` controls source-label handling/derived assessment; `column` names the external source column, not the classifier target selector. Use model `--target-column` to select a produced target. `external`, `external_override` and `consensus` require the configured label CSV to exist: a missing file is an error, not fallback.

External binary files conventionally use `patient_id,aki_label` with `-1`, `+1` or blank; **`0` is not a signed negative label**. Ordinal files use `patient_id,aki_stage` and `0..3` or blank. Duplicate patient/operation keys fail. Patient-only labels stay patient-level; operation-keyed labels require authoritative metadata. See the [fabricated example files](../examples/aki-labels/README.md).

### Provisional versus strict assessment

For every automatic creatinine-derived source, **`[labels] kind` selects the assessment path**. Merely adding a window or evidence file does not switch binary labeling into strict mode.

| Setting | What the code can conclude |
|---|---|
| `kind = binary` | Provisional occurrence from available eligible samples. Window is optional; if supplied, it caps observation. An observed trigger gives a positive. A valid preoperative reference plus samples with no trigger can give a **provisional negative**, without proving complete follow-up. Stage normally stays unknown, except an observed stage 3 |
| `kind = kdigo_stage` | Strict/evidence-derived assessment; explicit positive finite `window_hours` required. Reviewed live completion and eligible samples are required; a negative also needs a reference, adequate negative evidence and reliable follow-up. Submaximal severity requires maximum ascertainment; stage 3 is inherently maximal |

No valid postoperative samples or incomplete operation end leaves renal occurrence unknown. A positive trigger can establish occurrence without a ratio baseline; strict stage zero additionally requires a valid reference, no trigger, adequate negative evidence, maximum ascertainment and reliable follow-up. Synthetic tests validate these software rules, not their clinical adequacy.

For example, this is a **provisional binary** excerpt, even with a 72-hour cap:

```ini
; File: config/inputsModel.ini (merge, do not duplicate sections)
[labels]
source = creatinine
kind = binary
column = aki_label

[clinical_aki]
creatinine_parameter_id = kreatinine
creatinine_unit = umol/L
baseline_strategy = preoperative_last
window_hours = 72
threshold_profile = neonatal_2017
include_intraoperative_baseline = false
```

For strict stage assessment, set `kind = kdigo_stage` and `column = aki_stage`, retain the explicit window and supply reviewed evidence. Do not set evidence flags merely to make labels appear complete.

### Implemented creatinine rules and limits

Only serum creatinine is automated. Urine output/anuria, renal replacement therapy, maternal/gestational adjustment and the KDIGO 7-day relative-rise criterion are **not implemented**.

Extracted creatinine units must match the configured clinical unit. Staging then converts explicitly declared `umol/L` to `mg/dL` by division by `88.4` (unlike the raw extraction unit label):

| Stage | Implemented trigger within eligible observations |
|---|---|
| 1 | At least `1.5 × selected reference`, or a rise of at least `0.3 mg/dL` between **postoperative pairs** within 48 hours |
| 2 | At least `2 × selected reference` |
| 3 | At least `3 × selected reference`, or absolute `2.5 mg/dL` (`neonatal_2017`) / `4.0 mg/dL` (`kdigo_2012`) |

`preoperative_last` and `preoperative_min` select eligible preoperative references. `previous_lowest` starts from the preoperative minimum and lets earlier postoperative values lower later references. Intraoperative reference inclusion is opt-in (default false). Absolute stage 3 and a qualifying postoperative 0.3 rise can establish AKI without a ratio baseline.

Renal samples include the operation end, configured horizon and reviewed follow-up endpoint, but must be **strictly before** postoperative caps, explicit transitions and verified death. Without a horizon or other cap, provisional assessment does not imply a fixed observation period.

Strict follow-up is checked through the earliest of its horizon, explicit transition, death and any finite postoperative cap **except** one marked `next_operation_start`. This includes a legacy finite cap marked `unverified`; a finite endpoint must not be presented as clinically verified. An inferred next-start cap censors samples but does not itself shorten the negative-adequacy requirement.

The cited source is Zappitelli et al., *Developing a neonatal acute kidney injury research definition*, NIDDK workshop report, *Pediatric Research* 82 (2017), 569–573, [doi:10.1038/pr.2017.136](https://doi.org/10.1038/pr.2017.136). It does **not** validate this project's optional 72-hour postoperative protocol. Review mappings, criteria and coverage with qualified clinicians.

### Reviewed evidence, mortality and favourable outcome

`[outcomes] evidence_csv` contains exactly these unique columns, with common-clock minutes and a provenance value per row:

```csv
patient_id,operation_id,termination,renal_followup_end_minutes,renal_negative_adequate,renal_maximum_ascertained,verified_death_minutes,survival_verified_through_minutes,provenance
```

`termination` is `live`, `intraoperative_death` or `unknown`; flags are literal `true`, `false` or blank. `live` means completed without intraoperative death, **not** survival through a later horizon. Duplicate/unknown episode keys, malformed times, missing provenance, contradictory evidence and a configured-but-missing evidence file fail. An absent episode row asserts nothing.

```ini
; File: config/inputsModel.ini
[outcomes]
mortality_window_hours = 24
evidence_csv = examples/aki-labels/reviewed-outcome-evidence.csv
```

`mortality_window_hours` is positive/finite, independent of renal `window_hours`, and has **no default**. Without it, `D_i` stays unknown even if death/survival evidence is present. The source field `q_umcg_aki_marco.adm_deceased` is a candidate mapping, not a verified postoperative 30-day endpoint; extraction support does not establish that meaning. With an explicit horizon:

- `D_i=1` for verified death in inclusive `[operation_start, operation_end + mortality_window]`; explicitly reviewed intraoperative death also gives 1.
- `D_i=0` requires survival verified through the deadline; shorter/absent coverage leaves it unknown.
- Explicit `termination=intraoperative_death` makes that episode's postoperative renal outcome non-assessable.

```mermaid
flowchart TD
  B["Recorded renal bit B_i"] --> A{"Either adverse bit = 1?"}
  D["Recorded mortality bit D_i"] --> A
  A -->|yes| G0["G_i = 0 / favourable_label = -1"]
  A -->|no| Z{"Both bits = 0?"}
  Z -->|yes| G1["G_i = 1 / favourable_label = +1"]
  Z -->|no| U["Unknown / blank target"]
```

**Synthetic boundary example:** the checked-in episodes start at minute `600` and end at `660`. A 24-hour mortality window ends at `2100`. Death exactly at `2100` is positive; death at `2200` with verified survival through `2100` is negative for this window; survival only through `2099` is insufficient. These are fabricated examples, not clinical records.

### Selecting multiple-operation outcomes

- **`last`:** select the final episode result; an unknown final result never falls back to an earlier one.
- **`each`:** retain independently keyed episode results, with no patient-only label broadcasting.
- **`combined`:** `B_i` and `D_i` are independently 1 if any episode is 1, 0 only if every episode is 0, otherwise unknown. `G_i` is then recomputed from those adverse bits, not OR-combined. Maximum stage requires every episode staged, unless an observed stage 3 already establishes the ceiling. This is a distinct endpoint, not a final-operation result.

`highest_observed_stage` spans all assessed episodes even in `last`; it is not the selected final-operation target. Patient-only external adjudication remains patient-level and is not rewritten merely by selecting `last`. It becomes renal non-assessable if **all** indexed operations have reviewed intraoperative death; a later death alone does not erase established earlier/patient-level AKI.

`aki_evidence` is separate reviewed modality metadata: `scr`, `urine_output`, `either`, `both` or unknown. It is not inferred adequacy or mortality evidence. Optional model `--evidence-filter` is applied before splitting: `all` includes unknown; `scr` includes `scr`/`both`; `urine_output` includes `urine_output`/`both`; `either` includes every known tag; `both` includes only `both`.

## Troubleshooting feature columns

`Feature columns are missing from the matrix: ...` is an exact-header mismatch, not an AKI/mortality-window error. Compare case/spelling, `phase/parameter_id` and the builder's selected columns. Inspect just the header, never patient rows:

```bash
uv run python -c "import csv,sys; print(next(csv.reader(open(sys.argv[1], newline='', encoding='utf-8-sig'))))" path/to/patients_labeled.csv
```

`[features] parameter_ids` is comma-separated; model `--features preoperative/age preoperative/bmi` takes separate arguments. Feature names do not belong in the model INI. Rebuild a reviewed matrix when a requested column is absent.

Source: [`builder.py`](../src/preprocessing/inputsModel/builder.py), [`clinical_labels.py`](../src/preprocessing/inputsModel/clinical_labels.py), [`label_strategy.py`](../src/preprocessing/inputsModel/label_strategy.py), [`outcomes.py`](../src/preprocessing/inputsModel/outcomes.py).

**Next:** [split patients, fit transforms and evaluate →](modeling.md)
