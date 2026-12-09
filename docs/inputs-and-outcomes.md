# 2 · Inputs & outcomes

[Overview](../README.md) → [Preprocessing](preprocessing.md) → **Define the study** → [Modeling](modeling.md)

The input builder aggregates existing extraction files; it does not reread raw clinical CSVs, fit cohort transforms or train classifiers. Define the analysis unit, prediction landmark and outcome evidence **before** choosing features.

```mermaid
flowchart LR
  E["Extracted phase rows + operations.csv"] --> F["Prediction-time feature aggregation"]
  L["External AKI labels"] --> A["Operation assessments"]
  R["Reviewed outcome evidence when required"] --> A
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
| [`inputsModel.first.provisional.example.ini`](../config/inputsModel.first.provisional.example.ini) | First-operation observed stages, without manual review evidence |
| [`inputsModel.first.strict.example.ini`](../config/inputsModel.first.strict.example.ini) | First-operation strict assessment; genuine reviewed evidence required |
| [`inputsModel.lookback.each.example.ini`](../config/inputsModel.lookback.each.example.ini) | Per-operation observed stages with explicit prior-postoperative lookback opt-in |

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

## First-operation-only study

Align extraction, features, outcome evidence and cohort eligibility to **operation 1**, not the first operation with a usable label. Use the paired templates with reviewed copies of their placeholder mappings/paths:

```bash
uv run python -m src.cli parameters-extraction --input path/to/ref_exports --config config/parameters.first.example.ini --output-dir path/to/new_first_extract
uv run python -m src.cli inputs-model --config config/inputsModel.first.provisional.example.ini
```

The matching settings live in different INIs:

```ini
; Extraction INI: [settings]
[settings]
operation_mode = independent
postoperative_mode = first
```

```ini
; Input-builder INI: [labels]
[labels]
source = creatinine
kind = kdigo_stage
postoperative_mode = first
assessment = provisional
```

```mermaid
flowchart TD
  C["Canonical extraction + operation index"] --> V["Validated operation_001 view"]
  V --> F["Operation-1 predictors"]
  C --> A["All-operation outcome audit"]
  A --> S["Select operation 1, even if unknown"]
  F --> M["First-operation patient matrix"]
  S --> M
  A --> X["Later outcomes stay audit-only"]
```

- Point `paths.input_directory` at the **canonical extraction root**. The builder reads predictors only from its authoritative `views/operations/operation_001/`, validates selection metadata against canonical operation 1, and refuses missing/stale views rather than falling back to pooled features. Re-extract after changing modes; IDs must be chronological and contiguous from 1.
- Operation-1 predictors, postoperative renal/vital windows and the optional paired-creatinine requirement all refer to that operation. `cutoff_minutes`, if used, is elapsed from operation 1's start. Verify actual result availability at the prediction landmark, including untimed demographics.
- An unknown/incomplete first outcome stays unknown; a later known outcome is never substituted. Missing required operation/view metadata fails instead of producing a pooled row. External labels in first mode require `operation_id`, even when only one operation exists.
- The destination contains one patient matrix. `operation_labels.csv` preserves all scoped episode outcomes separately: `selected_operation_id`, `selected_for_analysis`, `selection_policy` and `selected_outcome_availability` identify the selection. `selected_aki_observed_stage` is selected severity; `all_operation_highest_observed_stage` is **audit only**, never the operation-1 target or a predictor.

Selection is not inclusion: `selected_for_analysis` identifies the chosen episode, not final cohort membership. The optional paired-creatinine filter may exclude an unknown first-operation case. `selected_outcome_availability` means **any endpoint** is available; the requested training target may still be blank.

For provisional ordinal training select `--target-column aki_observed_stage`. The strict template instead sets `assessment = strict` and a deliberately unsupplied `outcomes.evidence_csv`; supply genuine reviewed episode evidence using the [schema below](#reviewed-evidence-mortality-and-favourable-outcome). Parsing a template is not execution or clinical validation. Keep provisional, strict, combined and `each` outputs in separate destinations.

## Optional paired-creatinine training cohort

To require both preoperative and postoperative creatinine for labeled training data, merge this setting into the **input-builder INI referenced by your CLI/XML**, not the model INI:

```ini
[clinical_aki]
require_pre_post_creatinine = true
```

The default is `false`, preserving existing cohorts. It applies to `labels.source = creatinine`, `external_override` or `consensus`; external-only labeling rejects this option. Keep the existing explicit parameter ID, units, baseline strategy and threshold settings. If XML points to `inputsModel.example.ini`, that is the file to configure; changing a different local INI has no effect.

A row qualifies only with **a usable finite, positive, correctly unit-matched and timed pre-operation reference plus postoperative creatinine for the selected operation**:

- Pre-operation: the indexed operation's configured reference scope: local preoperative by default, or the explicit lookback policy below. An opted-in eligible prior-operation postoperative reading can satisfy this reference requirement; it remains postoperative in the source audit. Intraoperative reference inclusion cannot substitute for a pre-operation reference.
- Postoperative: the same existing renal observation window used by the assessor, including its horizon/follow-up endpoints and exclusive transition/cap/death limits. A measurement elsewhere in the patient's course is insufficient.
- `first`: require only operation 1's pair. `last`: require the final indexed operation's pair, never fall back earlier. `each`: filter each operation table independently. `combined`: every indexed operation must qualify; episodes are not silently removed from the combined endpoint.

This controls **labeled matrix rows**, before any classifier splits or fits transforms. It therefore restricts both training and validation population. It does not change outcome labels/thresholds, require every predictor to be complete, or add postoperative values/eligibility metadata as predictors. Targets can still be unknown when strict evidence is insufficient. `--unlabeled` deliberately skips the requirement, so inference never needs future measurements.

Rebuild into a reviewed fresh destination before training; existing matrices do not acquire the requirement automatically. All model families then consume that filtered matrix unchanged. `summary.json` adds `cohort_filter` with `rule = pre_post_creatinine`, `input_rows`, `included_rows` and `excluded_rows`. In `each`, the same counts appear per operation and the top-level totals count episodes, not unique people. Empty eligible cohorts produce header-only matrices and zero included counts; training still requires its usual class/sample minimums. Episode sidecars retain all original scoped outcomes, including excluded rows, for audit.

**Study limitation:** requiring postoperative measurements conditions inclusion on observed follow-up and can introduce selection/survivorship bias. Availability is not adequate negative follow-up, clinical adjudication or proof of generalization to patients without those measurements. Counts and sidecars remain sensitive.

## Reference lookback is not phase reassignment

`baseline_scope = local_preoperative` is the default. To select a chronological pre-operation reference independently of a possibly empty local-preoperative interval, merge these **input-builder** settings:

```ini
[clinical_aki]
baseline_scope = pre_operation_lookback
baseline_lookback_hours = 48
allow_previous_postoperative_reference = false
```

`48` is an illustrative positive finite lookback, **not a clinical recommendation**. Eligible reference times are in `[operation_start − 60 × lookback_hours, operation_start)`, on the common minute clock. A verified admission start raises the lower bound. Missing/unverified admission bounds remain explicitly unverified; they do not prove that the window stays within an admission.

Here, verified admission means complete, consistent configured admission markers across source documents, **not clinical adjudication**. The preoperative candidates must belong to the selected operation or have no operation ID; lookback is not a pool of every earlier phase.

- `allow_previous_postoperative_reference = false` excludes prior-operation postoperative readings. Explicit `true` admits eligible readings owned by an earlier operation, within that episode's postoperative interval/caps and the selected lookback. No future, selected-operation postoperative, untimed or invalid/unit-mismatched reference is admitted.
- Preoperative candidates retain compatible original operation ownership. The policy does not globally pool observations or change extraction phase assignment. An intraoperative reference remains a separate opt-in and does not satisfy the paired pre-operation requirement.
- Baseline strategies are unchanged: `preoperative_last`, `preoperative_min` or `previous_lowest`. A prior postoperative reading is an eligible **reference**, not proof of normal renal function; prior AKI can affect interpretation.
- Review `baseline_scope`, `baseline_lookback_hours`, `baseline_admission_boundary_status`, eligible-reading counts/reason, coincident-conflict status and `baseline_reference_*` provenance. Timestamp, original phase, operation ID, value/unit, source field and value origin remain auditable. Never use these follow-up/selection fields as predictors.

**Synthetic geometry:** operation 1 ends at minute `120`, operation 2 starts at `1000`, and no explicit transition exists. Its local preoperative interval is `[1000,1000)`. A reading at `900` still belongs to operation 1's postoperative phase; only an explicit previous-postoperative-reference opt-in plus a sufficient lookback can make it operation 2's reference. Nothing is reclassified as preoperative.

For independent repeated-operation studies, pair [`parameters.each.example.ini`](../config/parameters.each.example.ini) with [`inputsModel.lookback.each.example.ini`](../config/inputsModel.lookback.each.example.ini). The latter deliberately opts into prior-postoperative references. Review that choice rather than treating it as the default. Compare first/combined/independent experiments as different cohorts/endpoints, not interchangeable runs with an assumed common split.

## Prediction time and feature availability

`[features] parameter_ids` is comma-separated exact `phase/parameter_id` names. Numeric aggregations: `patient_mean`, `patient_median`, `patient_min`, `patient_max`, `patient_first`, `patient_last`. Categorical values use first nonempty, or last nonempty for `patient_last`; missing cells stay empty until training-only transforms.

- Canonical preoperative files can include later local-preoperative intervals. In `last`/`combined`, pointing at that root does **not** remove them automatically. Use a reviewed feature view appropriate to the prediction time; a combined view omits later local-preoperative reference rows and may not preserve complete later-operation renal evidence. `first` deliberately takes the canonical root and enforces the operation-1 feature view internally. Review predictors and outcome evidence separately.
- `cutoff_minutes` must be finite/nonnegative and limits **intraoperative** observations: common-clock minutes in a pooled build, elapsed minutes from the selected operation start in `first`/`each`. Untimed intraoperative observations are excluded when a cutoff is set; `first`/`each` reject unknown operation starts. This is not a general preoperative/result-availability filter.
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

For `first`/`last`/`combined`, `patients_labeled.csv` has one patient row; `--unlabeled` writes the same feature schema without targets. `operation_labels.csv` retains episode targets/evidence when available; `summary.json` reports exact build counts and missingness. Counts include small cells and are not de-identification.

## Targets and coding

| Recorded quantity | Signed model target | Meaning |
|---|---|---|
| `B_i ∈ {0,1,unknown}` | `aki_label ∈ {-1,+1,blank}` | Renal occurrence; `0→-1`, `1→+1` |
| `D_i ∈ {0,1,unknown}` | `mortality_label ∈ {-1,+1,blank}` | Death in explicitly configured interval |
| `G_i ∈ {0,1,unknown}` | `favourable_label ∈ {-1,+1,blank}` | Survival without postoperative AKI under configured windows; `+1` is favourable |
| Maximum stage when ascertainable | `aki_stage ∈ {0,1,2,3,blank}` | Separate ordinal target, not inferred from a binary positive |
| Assessable creatinine observed severity | `aki_observed_stage ∈ {0,1,2,3,blank}` | Provisional observed target, **not** clinically ascertained maximum stage |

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

For creatinine-derived sources, `[labels] kind` (`binary` or `kdigo_stage`) and **`assessment` are independent**. Assessment defaults to `provisional`; strict review is explicit opt-in. Merely adding a window/evidence file does not select strict assessment. External `aki_stage` remains externally adjudicated; this switch does not reinterpret supplied external labels.

| Setting | What the code can conclude |
|---|---|
| `assessment = provisional`, `kind = binary` | Available eligible samples can establish occurrence or a provisional negative. `window_hours` is optional; if supplied, it caps observation. No manually reviewed evidence CSV is required |
| `assessment = provisional`, `kind = kdigo_stage` | Explicit positive finite `window_hours` required. Assessable observed stages 0–3 are exported as `aki_observed_stage`, without requiring manual review evidence |
| `assessment = strict`, either kind | Explicit positive finite `window_hours` **and** configured `outcomes.evidence_csv` required. Reviewed live completion and eligible samples are required; a negative also needs a reference, adequate negative evidence and reliable follow-up. Submaximal `aki_stage` requires maximum ascertainment; stage 3 is inherently maximal |

No valid postoperative samples or incomplete operation end leaves renal occurrence/observed severity unknown. A positive trigger can establish occurrence without a ratio baseline; no trigger without a valid reference cannot establish observed stage 0. An assessable provisional zero/negative means no implemented trigger in available eligible samples, **not** adequate negative follow-up or absence of clinical AKI. Strict stage zero additionally requires a valid reference, no trigger, adequate negative evidence, maximum ascertainment and reliable follow-up. Strict builds can also retain observed severity separately from an unknown maximum. Provisional `aki_stage` retains the existing stage-3 ceiling exception; use `aki_observed_stage`, not that sparse column, for exploratory observed-severity learning. Synthetic tests validate software rules, not clinical adequacy.

For example, this is a **provisional binary** excerpt, even with a 72-hour cap:

```ini
; File: config/inputsModel.ini (merge, do not duplicate sections)
[labels]
source = creatinine
kind = binary
column = aki_label
assessment = provisional

[clinical_aki]
creatinine_parameter_id = kreatinine
creatinine_unit = umol/L
baseline_strategy = preoperative_last
window_hours = 72
threshold_profile = neonatal_2017
include_intraoperative_baseline = false
```

For strict stage assessment, set `assessment = strict` and `kind = kdigo_stage`, retain the explicit window and configure genuine reviewed evidence. `labels.column` names an external source column; it is not the classifier target selector. Do not set evidence flags merely to make labels appear complete. With `external_override`/`consensus`, assessment describes the creatinine component; inspect resolved source/provenance and unknown/suppressed targets rather than assuming a pure creatinine endpoint.

In mixed sources, an override can retain automatic observed severity different from the external clinical stage. Consensus can agree on the binary bit yet suppress the observed-stage target on ordinal disagreement; `automatic_aki_observed_stage` remains diagnostic. External-selected branches do not universally retain automatic baseline audit fields. Do not manufacture agreement by copying one target into another.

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

The optional [`parameters.mortality.example.ini`](../config/parameters.mortality.example.ini) extracts that kind of source-recorded flag as unphased `recorded_deceased` evidence. It does not derive `D_i` or establish survival from a missing flag; use reviewed evidence and an explicit horizon for `mortality_label`.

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

- **`first`:** select operation 1's own result, even if unknown. All-operation audit severity never replaces it.
- **`last`:** select the final episode result; an unknown final result never falls back to an earlier one.
- **`each`:** retain independently keyed episode results, with no patient-only label broadcasting.
- **`combined`:** `B_i` and `D_i` are independently 1 if any episode is 1, 0 only if every episode is 0, otherwise unknown. `G_i` is then recomputed from those adverse bits, not OR-combined. Maximum and observed-stage targets each require every episode's corresponding stage, unless a known stage 3 establishes that target's ceiling. This is a distinct endpoint, not a first/final-operation result.

`highest_observed_stage` spans all assessed episodes even in `last`; it is not the selected final-operation target. Patient-only external adjudication remains patient-level and is not rewritten merely by selecting `last`. It becomes renal non-assessable if **all** indexed operations have reviewed intraoperative death; a later death alone does not erase established earlier/patient-level AKI.

`aki_evidence` is separate reviewed modality metadata: `scr`, `urine_output`, `either`, `both` or unknown. It is not inferred adequacy or mortality evidence. Optional model `--evidence-filter` is applied before splitting: `all` includes unknown; `scr` includes `scr`/`both`; `urine_output` includes `urine_output`/`both`; `either` includes every known tag; `both` includes only `both`.

## Migrating earlier experiments

- v0.9.3 paired-creatinine filtering remains opt-in (`false` by default); local-preoperative references and `last` remain defaults. Provisional binary behavior remains the default assessment. Earlier automatic ordinal workflows now need explicit `assessment = strict` to preserve their reviewed-evidence policy.
- Local experiments that put provisional stages 0–3 under `aki_stage` changed that column's meaning. Those matrices/artifacts are **not clinical maximum-stage datasets**. Regenerate matrices under the explicit policy, then refit and reevaluate artifacts with `aki_observed_stage`; do not just rename an old model's target metadata.
- Use fresh extraction/views for `first`, and fresh matrix/model destinations for each policy/mode. Cohorts, endpoints, excluded rows and splits can differ. Keep reviewed provenance and research-only interpretation; no absence of death records implies survival.

## Troubleshooting feature columns

`Feature columns are missing from the matrix: ...` is an exact-header mismatch, not an AKI/mortality-window error. Compare case/spelling, `phase/parameter_id` and the builder's selected columns. Inspect just the header, never patient rows:

```bash
uv run python -c "import csv,sys; print(next(csv.reader(open(sys.argv[1], newline='', encoding='utf-8-sig'))))" path/to/patients_labeled.csv
```

`[features] parameter_ids` is comma-separated; model `--features preoperative/age preoperative/bmi` takes separate arguments. Feature names do not belong in the model INI. Rebuild a reviewed matrix when a requested column is absent.

Source: [`builder.py`](../src/preprocessing/inputsModel/builder.py), [`clinical_labels.py`](../src/preprocessing/inputsModel/clinical_labels.py), [`label_strategy.py`](../src/preprocessing/inputsModel/label_strategy.py), [`outcomes.py`](../src/preprocessing/inputsModel/outcomes.py).

**Next:** [split patients, fit transforms and evaluate →](modeling.md)
