# Phase-aware parameter extraction

## Aim

Each input patient family may contain one or more CSV parts, such as `ref_001.csv`, `ref_001_1.csv` and `ref_001_2.csv`. The extractor groups these into one patient ID, preserves every detected operation on one shared timeline, and exports phase-specific observations plus an authoritative operation index:

```text
results/parameters/
  preoperative/<patient_id>.csv
  intraoperative/<patient_id>.csv
  postoperative/<patient_id>.csv
  unphased/<patient_id>.csv
  operations.csv
  summary.csv
  manifest.csv
  patient_events_summary.csv
```

## Temporal definition

For an observation acquired at source timestamp `t`, the exported relative time is

\[\tau=\frac{t-t_{\mathrm{start}}}{60}\;\mathrm{minutes}.\]

Here `t` and the origin are internally represented as seconds. For a surgical timeline the origin is the first operation start; unphased records without a known operation use an explicitly reported first-observation origin. The extractor does not export calendar timestamps.

For each operation `i`, phase membership is

- **Original preoperative history:** `t < first_operation_start`.
- **Intraoperative:** `operation_start_i <= t < operation_end_i`.
- **Postoperative:** `operation_end_i <= t < effective_postoperative_end_i`; the effective cap is the earliest configured postoperative end, known admission end, or next operation start. The next operation caps the preceding postoperative interval even if its explicit cap is blank.

Inter-operation gaps remain postoperative; they are never included in the union of operation intervals. Durations sum the separate operation lengths rather than spanning the gaps.

**Missing required boundaries:** time-assigned observations cannot be reliably assigned to all phases. The extracted event frequency inventory may still include events; the dashboard does not fabricate an operation end.

## Operation boundaries

The uploaded extractor searches configured `fields` for case-folded **substring** matches against each comma-separated phrase. Compound Epic event cells may include `|` separators. A single matching phrase can therefore identify a compound string.

```ini
[boundary.operation_start]
fields = epic.EVENTS.EVENT
phrases = Aankomst OK | Start anesthesie, surgery start, operation start

[boundary.operation_end]
fields = epic.EVENTS.EVENT
phrases = Afronden zorg | Stop anesthesie, surgery end, operation end
```

The configured timeline coalesces repeated aliases for one open operation, pairs usable starts and ends, and retains an unmatched final start as incomplete. Repeated event copies across source files are deduplicated after per-document admission checks. Ambiguous marker matches across roles, malformed recognized timestamps, end markers before any start, and contradictory admission/boundary evidence fail validation rather than silently changing the timeline. Additional same-role marker copies that do not alter chronological pairing are coalesced; validate source event semantics before treating close timestamps as separate operations. Do not assume anesthesia end is surgical closure without validating event semantics.

## Parameter INI schema

```ini
[parameter.age]
phase = preoperative
source_fields = epic.DEMOGRAPHICS.age
type = numeric
unit = months
timed = false

[parameter.kreatinine]
phase = preoperative, postoperative
source_fields = epic.LAB.Kreatinine (umol/L)
type = timeseries
unit = umol/L
timed = true
```

- `phase`: one or more of `preoperative`, `intraoperative`, `postoperative`; multi-phase entries must be timed. Omit it or set `phase = none` for explicitly phase-independent `unphased` output.
- `type`: `numeric`, `timeseries`, `str` or `bool`.
- `source_fields`: comma-separated aliases, matched against source CSV headers.
- `timed=false`: supports static preoperative or unphased values; the value is shown as untimed and is not located on the chart's time axis.
- `unit`: a display string; the extractor **does not automatically convert recorded measurement units**, except in a configured derived formula such as BMI.

`source_fields` and `[boundary.*].fields` accept header names from any source namespace, not only `epic.*`; header matching normalizes case and whitespace. For example, `q_umcg_aki_marco.adm_deceased` can be configured as a parameter source. Choose its phase, type, and timing from the source data dictionary. Boundary fields are independent and must contain timestamped event text; a status field is not a boundary marker unless it actually encodes such events.

## Output schema

The observation CSV header is:

```csv
time_minutes,parameter_id,value,unit,type,source_field,value_origin,operation_id
```

`value_origin` is `observed` for raw data and e.g. `derived_bmi_from_weight_height` for a BMI calculation. `operation_id` is blank when no operation owns the observation (including original preoperative history and unphased data). An empty `time_minutes` means an untimed clinical attribute, **not** operation time zero.

`operations.csv` stores `patient_id`, `operation_id`, operation start/end and the effective postoperative cap on the shared minute clock. `summary.csv` records the detected operation count, validation/origin metadata and phase row counts. The canonical phase CSVs retain all postoperative evidence.

`[settings] operation_mode = independent` additionally creates `views/operations/operation_NNN/`, one analysis view per detected operation. Each view retains the original patient ID and original pre-first-operation history, includes only the selected operation, and records `selected_operation_id`; patients without that operation are omitted from that view. `operation_mode = combined` creates `views/combined/`, using the union of operation intervals. `[settings] postoperative_mode = last|each|combined` selects postoperative evidence for these views without removing it from canonical outputs: `last` retains only the final operation's postoperative interval, `each` retains the matching interval in each operation view, and `combined` retains all intervals in the combined view. On re-extraction, only recorded, unchanged generated view files are reconciled to the current operation and patient set; obsolete recorded CSVs and their empty directories are removed so downstream builders do not consume stale rows. Symlinked view directories/files and paths resolving outside the configured output root are rejected before cleanup or writing.

### Managed views and upgrading existing outputs

`views/.generated-views.json` records the generated CSV paths and their SHA-256 digests. Before changing canonical outputs, extraction validates the existing view tree against that record. Unknown files, edited managed files, invalid manifests, and manual files colliding with output targets are refused without changing existing outputs. Keep manual analyses outside `views/`; cleanup never recursively deletes an operation directory merely because its name matches `operation_NNN`.

**Upgrading older outputs:** unmarked legacy views are not automatically adopted or overwritten. Move the existing `views` directory aside and regenerate, or select a new output directory. Preserve the old directory until you have checked the regenerated results. Canonical-output cleanup is unchanged. Ownership preflight is not a cross-process lock or an all-output transaction; an I/O failure after preflight can still leave partial outputs.

## Epic event visibility

The extractor automatically writes timestamped `epic.EVENTS.EVENT` values as `parameter_id=epic_event` into the corresponding phase CSV, with `value_origin=observed`. The separate `patient_events_summary.csv` is **counts only**; it does not encode timing and cannot recreate chronological events. Plotting loads the timed `epic_event` rows even if they are not included in the numeric parameter selection.

If you change the source CSV or boundary phrases, rerun `parameters-extraction`; simply replotting cannot recover events or boundaries that were never exported.

## Data integrity

The pipeline assumes `unixtime` is Unix seconds or milliseconds; ISO timestamp fields are also accepted. Confirm timezone and source timestamp interpretation before clinical analysis. Independent views are analysis datasets, not separate patients; keep `patient_id` unchanged. For outcome modelling, ensure no postoperative variable enters a preoperative prediction feature. This module does not assign KDIGO stages or provide outcome labels by itself.

## Derived parameter registry

`derive = bmi` and `derive = operation_duration` are available. They are calculated after raw patient observations have been extracted, without altering original measurements. The dispatcher in `src/preprocessing/parameters/derivation.py` is extensible with `@register("method")`. Operation duration is an intraoperative summary with blank `time_minutes`: independent views carry each selected operation's duration, while the canonical/combined output sums actual operation durations without including postoperative gaps. See [Derived parameters](derived-parameters.md) for details and precautions.
