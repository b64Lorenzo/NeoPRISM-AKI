# 1 · Preprocessing

[Overview](../README.md) → **Inspect & extract** → [Inputs & outcomes](inputs-and-outcomes.md) → [Modeling](modeling.md)

Turn approved CSV exports into explicitly mapped observations on one patient-relative clock. Work in fresh output directories; neither filenames nor plots establish clinical identity, units or evidence completeness.

## Filename identity

Only the deterministic `ref` policy is supported:

```text
ref_<patient-id>.csv
ref_<patient-id>_<part>.csv
ref_<patient-id>_part<part>.csv
ref_<patient-id>_part_<part>.csv
```

| Rule | Consequence |
|---|---|
| Case-sensitive `ref_`; case-insensitive `.csv` extension | `ref_13.CSV` is accepted |
| ID permits ASCII letters, digits, hyphens and internal underscores | Spelling/leading zeros are retained; `ref_0013` and `ref_13` differ |
| Base file is part 0; explicit part is positive and unpadded | `ref_13_10.csv` means family `ref_13`, part 10, even without siblings |
| Numeric and `_part` spellings share one part namespace | `ref_13_1.csv` plus `ref_13_part1.csv` is a collision |
| Families are directory-scoped | Inventory keeps directories separate; extraction rejects duplicate resulting patient IDs across directories |

**Migration:** v0.9.0 made a final positive unpadded numeric suffix a part number. A literal ID ending in that pattern needs an approved naming/mapping convention. Do not infer identity or rename clinical records to force a match. Reconcile old family IDs, labels and admissions, then regenerate downstream outputs in fresh destinations. File-part order is not clinical chronology; family totals are not verified patient counts.

Source: [`src/utils/patient_files.py`](../src/utils/patient_files.py).

## Inspect before extracting

These commands use placeholder input paths; replace them only with approved sources.

```bash
uv run python -m src.cli csv-header --input path/to/ref_exports --output-dir path/to/new_inventory --grouping ref
uv run python -m src.cli csv-header --input path/to/ref_exports --output-dir path/to/new_scan --field epic.EVENTS.EVENT
```

- **Header-only:** reads bounded header records, not event/value rows.
- **`--field` / `--fields`:** explicitly opts into row scanning. Selections are literal, case-sensitive and vendor-independent. Duplicate headers remain separate positions; missing requested fields still produce summaries.
- **`--event-reports`:** explicitly requests legacy normalized event-row reports; it is not automatic header inspection.

| Output | Meaning |
|---|---|
| `header_inventory.csv`, `header_summary.md` | File/part identity, one-based header positions, schema and counts |
| `field_summary.csv` | Requested-field coverage, empty and unavailable cells |
| `field_values.csv` | Complete literal values with occurrence/file frequencies |
| `field_observations.csv` | Every selected slot, including duplicates and record ordinal |
| `field_<name>_summary.md` | Per-field coverage and full frequency table |

Whitespace, case, `NA`, `nan`, codes and formula-looking strings stay literal. Empty means exactly `""`; absent columns create no observations; short rows mark unavailable cells. Frequencies count cells/files, not patients. High-cardinality fields can produce large reports.

Reports are **unsuppressed sensitive exports**, not de-identified summaries. CSV quoting does not neutralize spreadsheet formulas. Header-only reruns leave old value reports; reduced selections can leave old summaries. Use fresh destinations and keep reports/transcripts outside Git.

Publication checks symlinks, input/output collisions and escaping targets, and stages parsing before replacing individual reports. It is not a whole-set transaction or cross-process lock. Use trusted single-writer directories; explicit inputs inside the output subtree are rejected.

## Configure and extract

The CLI default is `config/parameters.ini`; [`parameters.example.ini`](../config/parameters.example.ini) is a template, not an instruction to overwrite local mappings.

```bash
uv run python -m src.cli parameters-extraction --input path/to/ref_exports --config config/parameters.example.ini --output-dir path/to/new_extract
```

| INI section / key | Contract |
|---|---|
| `[timestamps] fields` | Explicit source timestamps; verify timezone and Unix seconds/milliseconds |
| `[boundary.operation_start]`, `[boundary.operation_end]` | Explicit `fields` and case-folded substring `phrases`; marker semantics require source review |
| Optional postoperative/admission boundaries | Configure `[boundary.postoperative_end]`, `[boundary.admission_start]`, `[boundary.admission_end]` when verified |
| `[parameter.<id>] phase` | Clinical phase(s); omitted/`none` is `unphased`; multiphase values require timing |
| `source_fields`, `type`, `timed` | Explicit aliases; `numeric`, `timeseries`, `str`, `bool`; preserve untimed data as untimed |
| `unit` | Raw-value display/configuration label, **not automatic measurement conversion** |
| `derive` | Registered deterministic formula; see below |

Names do not establish clinical meaning. An anesthesia/OR marker is not automatically incision/closure; a status field is not a timestamped event. Parameter aliases are normalized for case/whitespace, not vendor semantics. Merely changing an age label from months to years does not convert values.

### Source-recorded mortality flag

To extract a patient-level source flag without inferring an outcome window, use [`parameters.mortality.example.ini`](../config/parameters.mortality.example.ini):

```bash
uv run python -m src.cli parameters-extraction --input path/to/ref_exports --config config/parameters.mortality.example.ini --output-dir path/to/new_mortality_extract
```

The example maps the candidate header `q_umcg_aki_marco.adm_deceased` to unphased Boolean parameter `recorded_deceased`. Confirm the exact header and value encoding with the approved source data dictionary; edit `source_fields` for a different Boolean field. The `bool` parser recognizes `1`/`1.0`, `true`, `yes`, `y`, `dead`, `deceased`, `died` as true and `0`/`0.0`, `false`, `no`, `n`, `alive` as false. Empty or unrecognized values are omitted, not treated as survival. Repeated source observations remain separate rows in `unphased/`; they are not aggregated. This flag is recorded evidence only: it supplies no death time or follow-up horizon and does not create `mortality_label`. Keep it out of predictors; `recorded_deceased` is reserved as outcome metadata.

### Clock and operation phases

For source timestamp `t`, `time_minutes = (t − origin) / 60`. The origin is the first operation start, or the first observation when no operation exists. The latter is not a verified surgery origin. All operation/evidence minutes share this clock.

![Synthetic two-operation timeline showing half-open phases and a confirmed next-preoperative transition](figures/operation-timeline.svg)

The drawing is schematic, not patient data. With an explicit transition, postoperative observation for operation 1 stops there and operation 2's local preoperative interval begins.

| Phase | Half-open interval / ownership |
|---|---|
| Before operation 1 | Before its start; `preoperative`, blank `operation_id` |
| Local preoperative | `[confirmed transition, next start)`; next operation's ID |
| Intraoperative | `[start, end)`; indexed operation's ID |
| Postoperative | `[end, effective cap)`; indexed operation's ID |

The effective exclusive postoperative cap is the earliest configured postoperative boundary, next operation start or known admission end. `postoperative_end_minutes` exports this cap; `postoperative_transition_minutes` preserves explicit transition evidence separately. Status is `explicit`, `next_operation_start`, `admission_end` or `unverified`.

A next-start fallback creates **no intervening local-preoperative interval** and does not prove complete negative follow-up. A finite legacy cap without transition evidence can leave an unassigned gap. No known cap permits open-ended assignment marked unverified, not proven infinite follow-up. At/after an incomplete final operation's start, timed data are unassigned. The timeline does not infer death.

Admission checks run **within each source document before merging**. `admission_consistency=if_present` leaves missing evidence unverified; `strict` requires both boundaries in every document. Conflicts fail in either mode, as do operations outside verified bounds. Repeated aliases are coalesced; contradictory boundaries and malformed recognized timestamps fail.

### Exports and view selection

Canonical output contains `preoperative/`, `intraoperative/`, `postoperative/`, `unphased/` CSVs, plus `operations.csv`, `summary.csv`, `manifest.csv` and `patient_events_summary.csv`.

```csv
time_minutes,parameter_id,value,unit,type,source_field,value_origin,operation_id
```

Blank time means **untimed**, not zero. `value_origin` distinguishes observations from named derivations. `operations.csv` is the authoritative operation index. `patient_events_summary.csv` is an **untimed event-value frequency table containing patient IDs, source-field names, literal event text and counts**; it is sensitive and cannot reconstruct timing. Timed `epic_event` rows support dashboard events, but automatic capture is limited to the legacy `epic.EVENTS.EVENT` / `epic.EVENT.name` fields. Configuring another boundary field does not automatically create those event rows.

| `[settings]` | Analysis view |
|---|---|
| `operation_mode = combined` (default) | `views/combined/`; before-first-operation history and selected operation intervals |
| `operation_mode = independent` | `views/operations/operation_NNN/`; one indexed operation per view |
| `postoperative_mode = last` (default) | Final-operation postoperative selection |
| `postoperative_mode = first` | Requires `operation_mode = independent`; authoritative operation-1 view for first-operation-only inputs |
| `postoperative_mode = each` | Preserve matching episode selections; input building also needs independent operation views |
| `postoperative_mode = combined` | Combine selected postoperative evidence; not the final-operation endpoint |

Canonical evidence remains separate from view selection. Independent views repeat the same people; they are not independent patients. A union of operation intervals excludes intervening gaps and is not a continuous longitudinal course.

For a first-operation study, use [`parameters.first.example.ini`](../config/parameters.first.example.ini) with the matching [first input-builder template](inputs-and-outcomes.md#first-operation-only-study). The new template uses **placeholder** fields/markers, not verified clinical mappings. `views/operations/operation_001/` selects operation 1; canonical phase files and the all-operation index remain available for outcome audit. The builder refuses stale/missing selection metadata and does not substitute canonical pooled predictors. Re-extract after changing the mode.

For per-operation studies, [`parameters.each.example.ini`](../config/parameters.each.example.ini) sets `independent`/`each`. The input-builder INI must match. A [baseline lookback](inputs-and-outcomes.md#reference-lookback-is-not-phase-reassignment) changes reference eligibility only: a prior postoperative observation keeps its original phase and operation ID, even when explicitly allowed as a later operation's reference. Admission bounds/status are exported to `operations.csv`; unverified bounds do not become verified through view selection or lookback.

`views/.generated-views.json` records generated paths and SHA-256 digests. Edited/unrecorded files, collisions, symlinks and path escapes fail preflight; cleanup removes only recorded unchanged outputs. For unmarked legacy views, move the old directory aside or choose a fresh destination, regenerate, compare, then retire only safe files. Ownership is not a cross-process lock or whole-output transaction; I/O failures may leave partial output. Keep manual analyses outside `views/`.

## Deterministic derived values

Derivations are **patient-local formulas**, not cohort imputation. Existing valid observations win; missing dependencies stay missing. Cross-patient statistics are fitted only later, on the training split.

- **BMI:** `weight_kg / height_m²`; mass `kg`, `g`, `lb`; height `m`, `cm`, `in`. Explicit dependency IDs/units are required and declared units must agree. The BMI parameter is untimed, numeric and preoperative. Latest valid timed preoperative values are preferred, otherwise one unique untimed value may be used. Canonical BMI uses before-first-operation history; operation views use the episode's local scope. Provenance: `derived_bmi_from_weight_height`.
- **Operation duration:** `end − start`, in configured minutes/hours/days. Canonical combined duration requires **all detected operations to be complete**, then sums their durations excluding gaps; it is not a partial sum when an episode is unfinished. A selected view uses that episode's bounds. Missing/incomplete boundaries remain missing. This is not automatically incision-to-closure time or hospital length of stay.

For example, merge this into a reviewed catalog containing `weight` and `height` in matching units; do not duplicate sections:

```ini
[parameter.bmi]
phase = preoperative
source_fields =
type = numeric
unit = kg/m^2
timed = false
derive = bmi
weight_parameter_id = weight
height_parameter_id = height
weight_unit = kg
height_unit = cm
```

The [template](../config/parameters.example.ini) includes dependencies. To add a formula, register a fixed name with `@register("method")`; implement `(DerivationContext, Parameter) -> DerivedValue | None` in [`derivation.py`](../src/preprocessing/parameters/derivation.py). Validate units/configuration, use only patient-local rows/bounds, return `None` for insufficient evidence, and reject nonfinite results. No evaluated expressions, dynamic imports or cohort statistics. Chained formulas retry; unresolved cycles stay missing.

## Plot and review

```bash
uv run python -m src.cli plotting --config path/to/reviewed-plotting.ini
```

Plotting reads extracted CSVs. **Patient dashboards** additionally consume operation windows/events, with scalar-summary fallback when no windows are available. Ordinary time-series/patient-timeline charts group lines by patient, not operation, and do not consume those windows. No plot re-detects boundaries or infers operation end from its last point. Re-extract after changing sources, boundaries or derivations.

| Plot configuration | Selection ownership |
|---|---|
| `[selection]` | General plots and shared patient filter |
| `[missingness]` | Own parameter IDs and phases |
| `[parameter_availability]` | Own parameter IDs and phases |
| `[value_heatmaps]` | Own IDs, phases and numeric/timeseries aggregation |
| `[patient_dashboards] enabled = true` | One sensitive HTML report per patient |

The three specialized selections do **not** inherit `[selection] phases`: omitted, empty or `all` phases expands to the three clinical phases. Their IDs must be explicit or `all`; empty/unknown IDs, duplicate/unknown phases or mixing `all` with explicit values fails. General `[selection]` instead allows empty ID filters (no ID restriction) but does **not** accept literal `all` for IDs/phases. Use `kreatinine`, not `creatinine`, with the checked-in parameter catalog. See [`plotting.example.ini`](../config/plotting.example.ini).

`Present` means at least one valid extracted observation for a patient/parameter/phase, including derived values. It does not distinguish an absent source column from invalid values or unavailable boundaries. `max_patients` limits displayed IDs, not the verified cohort denominator. Heatmap scaling is descriptive, not model preprocessing.

| If a plot looks wrong | Check first |
|---|---|
| Missing BMI / duration | Dependencies, units, `value_origin` / complete selected-operation bounds |
| Missing phase | `operations.csv`, then legacy metadata |
| No dashboard events | Timed `epic_event` rows from supported source fields, not untimed event-frequency summaries |
| Unexpected columns or values | Explicit IDs/phases and aggregation, rather than `all` |

Absence on a plot is not a clinical finding. Dashboards may expose identity and observations even without calendar dates.

**Next:** [choose prediction-time features and define outcomes →](inputs-and-outcomes.md)
