# Phase-aware extraction

Group raw files by the [ref-only convention](csv-inventory-and-logging.md#filename-identity), preserve operation identities, and export timed observations on one patient clock. This synthetic example uses placeholders:

```bash
uv run python -m src.cli parameters-extraction --input path/to/ref_exports --config config/parameters.example.ini --output-dir path/to/new_extract
```

Review a copy of the example configuration; `--help` lists CLI options.

## Clock and operation phases

For source time `t`, export `time_minutes = (t - origin) / 60`. The origin is the first operation start, or the first observation if no operation exists. The clock is relative, not a calendar date. Verify source time units, epoch scale and timezone before configuration.

```mermaid
flowchart LR
  H[Before operation 1: preop, no operation ID] --> I1[Operation 1: intraop]
  I1 --> P1[Postop to exclusive effective cap]
  P1 -->|confirmed earlier transition| L2[Operation 2: local preop]
  L2 --> I2[Operation 2: intraop]
  P1 -->|cap inferred at next start| I2
  P1 -->|legacy cap without transition evidence| U[Unassigned gap]
  U --> I2
```

| Phase | Interval / ownership |
|---|---|
| Before-first-operation history | Before operation 1; `preoperative`, blank `operation_id` |
| Local preoperative | `[confirmed transition, next operation start)`; `preoperative`, next operation's ID |
| Intraoperative | `[operation_start, operation_end)`; indexed operation's ID |
| Postoperative | `[operation_end, effective_postoperative_end)`; indexed operation's ID |

The effective exclusive postoperative cap is the earliest configured postoperative boundary, next operation start, or known admission end. Exported `postoperative_end_minutes` is that effective cap; `postoperative_transition_minutes` preserves explicit transition evidence separately. `transition_status` is `explicit`, `next_operation_start`, `admission_end`, or `unverified`.

A confirmed earlier transition starts the next operation's local preoperative interval. A fallback cap at the next start has no intervening interval. A finite legacy cap without transition evidence can leave the gap unassigned. A blank cap is not verified infinite follow-up: when no cap is known, the runtime may classify the postoperative phase as open-ended with status `unverified`. A final operation without an end is incomplete; timed observations at/after its start are unassigned. The timeline does not infer death or clinical follow-up.

## Explicit mappings

Configure `[timestamps] fields` and both `[boundary.operation_start]` and `[boundary.operation_end]`. Optional boundaries: `[boundary.postoperative_end]`, `[boundary.admission_start]`, `[boundary.admission_end]`. Each configured boundary's `fields` and `phrases` are explicit, case-folded substring matches. Review source semantics; an anesthesia/OR marker is not automatically incision/closure.

Repeated aliases are coalesced after per-document admission checks. Ambiguous roles, malformed recognized timestamps, ends before starts and contradictory boundaries fail validation. No parameter/event ID, vendor field or source unit is inferred from its name.

| `[parameter.<id>]` key | Meaning |
|---|---|
| `phase` | `preoperative`, `intraoperative`, `postoperative`; multiphase values require timing; omitted/`none` means `unphased` |
| `source_fields` | Explicit CSV aliases; normalized for case/whitespace, not vendor semantics |
| `type` | `numeric`, `timeseries`, `str`, or `bool` |
| `timed` | False for static preoperative/unphased values; duration is an explicit derivation exception |
| `unit` | Display/configuration label, not automatic raw-measurement conversion |
| `derive` | Registered formula; see [derived parameters](derived-parameters.md) |

Status fields are not timestamped boundaries unless the source actually encodes those events. Reconcile source mappings, units and clinical meanings with the data dictionary.

## Exports and views

Canonical output contains `preoperative/`, `intraoperative/`, `postoperative/`, `unphased/` patient CSVs plus `operations.csv`, `summary.csv`, `manifest.csv`, and `patient_events_summary.csv`.

```csv
time_minutes,parameter_id,value,unit,type,source_field,value_origin,operation_id
```

- Blank `time_minutes` means **untimed**, not zero. `value_origin` distinguishes `observed` from named derivations.
- `operations.csv` records `operation_start_minutes`, `operation_end_minutes`, effective `postoperative_end_minutes`, `preoperative_start_minutes`, `postoperative_transition_minutes`, `transition_status`, and `complete` on the common clock.
- Timed `epic_event` rows support event charts; `patient_events_summary.csv` contains counts only and cannot reconstruct timing.

| `[settings]` | View |
|---|---|
| `operation_mode = independent` | `views/operations/operation_NNN/`, one indexed operation per view; operation 1 may include before-first-operation history, later views contain only their local preoperative interval |
| `operation_mode = combined` (default) | `views/combined/`; retains before-first-operation preoperative history and combines selected operation intervals |
| `postoperative_mode = last\|each\|combined` (default `last`) | Selects final, matching or combined postoperative evidence in views; canonical evidence is retained |
| `admission_consistency = if_present\|strict` (default `if_present`) | Missing markers leave admission status unverified; `strict` requires both admission boundaries in every source document; conflicts fail in either mode |

Independent views are alternate analyses of the same patients, not new independent patients. Combining them requires a patient-grouped split. Neither view type represents every moment of a longitudinal course.

## Managed-view migration

`views/.generated-views.json` records generated paths and SHA-256 digests. Preflight rejects unknown/edited files, invalid manifests, manual collisions, symlinks and escaped paths before canonical writes. Cleanup removes only recorded unchanged generated files and empty directories. Keep manual analyses outside `views/`.

For unmarked legacy views, move the old `views` aside or choose a fresh output directory, regenerate, then compare before discarding anything. Ownership is neither a cross-process lock nor a whole-output transaction; an I/O failure may leave partial output. Rerun extraction after source/boundary changes; replotting cannot recover unexported evidence.
