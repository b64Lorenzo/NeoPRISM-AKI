# CSV inventories, identity and logging

Local inspection, not adjudication: filenames and headers do not verify patient/admission identity, units, timing or outcomes.

## Filename identity

`ref` is the **only supported** grouping policy in the current candidate. CLI, INI and XML reject the removed `conservative` and `numbered` modes; migrate filenames to the declared grammar only after identity review:

```text
ref_<patient-id>[_partN|_part_N].csv
```

| Rule | Examples / meaning |
|---|---|
| Case-sensitive `ref_`; case-insensitive extension | `ref_13.CSV` accepted |
| ID: ASCII letters, digits, hyphens and internal underscores | `ref_0013`, `ref_13` and `ref_13_1` stay distinct |
| Base is part 0; shards require `_partN` or `_part_N` with a positive unpadded ASCII number | `ref_13.csv`, `ref_13_part1.csv`, `ref_13_part_2.csv` |
| Numeric order; no sibling/base requirement or 99-part limit | Singleton `ref_13_part_10.csv` remains family `ref_13` |
| Families isolated by containing directory | Same spelling in different directories is not merged |

`ref_13_1.csv` is the distinct patient ID `ref_13_1`, not a shard of `ref_13`. `ref_13_part0.csv`, `ref_13_part01.csv`, `ref_13_part_0.csv`, `ref_13_part_01.csv`, `ref 13.csv`, `Ref_13.csv` and `ref.csv` are invalid. The suffix `_partN` / `_part_N` is reserved for shards, so a patient ID ending in that pattern cannot be represented unambiguously by this grammar. The prefix is case-sensitive; `.csv` extension matching is case-insensitive. Patient ID spelling (including case and leading zeros) is preserved. File-part order is not clinical chronology. Families are grouped within their containing directory; extraction rejects a duplicate resulting patient ID across directories.

**Migration:** use only `ref_<patient-id>[_partN|_part_N].csv`; bare numeric suffixes remain part of the patient ID. Singleton shards need no base or sibling. Do not rename raw files to force acceptance; reconcile identity first and use approved copies. Regenerate reports/extractions in fresh destinations. Family counts are not verified patient denominators.

## Header versus value scans

```bash
uv run python -m src.cli csv-header --input path/to/ref_exports --output-dir path/to/new_inventory --grouping ref
uv run python -m src.cli csv-header --input path/to/ref_exports --output-dir path/to/new_field_inventory --field epic.EVENTS.EVENT --field epic.INGREEP.AN_PROC_NAME
```

Example field names are literal selections, **not inferred clinical defaults**. Use `--help` for optional output paths and aliases.

```mermaid
flowchart LR
  C[CSV inputs] --> H[Bounded header records]
  H --> R[Header inventory / summary]
  C -->|explicit field selection| F[Stream literal cells]
  F --> V[Full observations / frequencies / field Markdown]
  C -->|event-reports opt-in| E[Legacy event reports]
```

| Output | Contents |
|---|---|
| `header_inventory.csv` | Input/relative filename, convention family/part, one-based column position, exact header |
| `header_summary.md` | Schemas, header presence, filename-family counts, source-class index and files refreshed |
| `field_summary.csv` | Requested-field availability, slots, empty/unavailable cells, distinct values |
| `field_values.csv` | Every distinct literal value, occurrence and distinct-file counts; no top-N limit |
| `field_observations.csv` | Every selected slot, duplicates included; input ordinal, filename, logical data-record ordinal, column, field, value, `cell_present` |
| `field_<source-field>_summary.md` | Per-field availability and complete frequency table; unsafe/long/conflicting names get sanitized/hash suffixes listed in the header summary |

Without field selections or `--event-reports`, only bounded first logical records are read, including quoted-newline/tab-separated headers; no data-row scan. `--field`/`--fields` accept multiple/repeated selections. Matching is literal, case-sensitive and vendor-independent. Blank/duplicate requests fail; duplicate source-column names remain separate positions. Quote names containing spaces. An absent requested field still gets a summary.

### Literal semantics and privacy

- Absent columns create no observations. Short-row cells are unavailable (`cell_present=false`); present empty strings count as empty values.
- Case, whitespace, `NA`, `nan`, numeric codes and formula-like strings remain literal. Nonempty means not exactly `""`, not clinically nonmissing.
- Frequencies count cells/files, not patients. Percentages include present empty cells, exclude unavailable cells, round to two decimals; descending count then literal value breaks ties.
- Record ordinals count logical CSV records, not lines. Observation rows stream; frequency memory scales with distinct value/file combinations. High cardinality can produce large reports.
- Selected-field scans validate UTF-8/BOM with CP1252 fallback, even for late invalid UTF-8; mixed encodings are unsupported. Header-only mode does not gain a data scan.
- **All CSV/Markdown inventories are unsuppressed sensitive exports.** Filenames or literal values may identify patients; field summaries are not safe merely because dedicated patient filenames are omitted. Keep reports/transcripts private and outside Git. CSV quoting does not neutralize spreadsheet formulas.

`--event-reports` adds `event_values.csv`, `event_values_summary.md`, `patient_events.csv`. Unlike literal inventories, its legacy reader normalizes `epic.EVENTS.EVENT` / `epic.EVENT.name`, trims values and excludes empty/`na`/`n/a`/`null`/`none`/`nan`. Duplicate families across directories fail rather than merge; duplicate-column handling and encoding detection are less strict. Neither mode infers clinical phases. Direct `write_field_reports(..., grouping="ref")` validates/orders families; omitting grouping skips ref-family grouping but retains path-sorted discovery order.

## Publication and XML

Targets are preflighted for input collisions (including hardlinks) and symlinks. Parsing is staged before per-file replacement: failures before publication preserve old reports, but publication is not a set-wide transaction or lock. Use trusted single-writer directories. Header-only reruns leave old value reports; reducing selections leaves old field Markdown. Prefer fresh destinations.

Explicit inputs inside the output subtree are rejected, even when automatic discovery would exclude that subtree. XML `csvHeader` runs first, has independent inputs/output and accepts `grouping="ref"` plus literal `<field>` children. Whitespace inside `<field>` is significant. Disabled/omitted stages read no input or create reports; local XML is not rewritten/enabled. See [XML](xml-pipeline.md).

## Logging

After successful argument parsing, `logs/pipeline.log` opens append-only before XML loading; `--help`/usage errors do not start logging. API pipeline calls also log start. Entries use UTC structural text:

```text
YYYY-MM-DDTHH:MM:SSZ|INFO|pipeline|stage_started run=<invocation-id> stage=csv_header
```

Starts, completions, failures and interruptions share an invocation ID; nested calls reuse it. Old history, including JSON lines, stays intact. Only allowlisted structural metadata is persisted—not source paths, filenames, identifiers, raw values or arbitrary exception messages. Console diagnostics **can contain sensitive details**. An unwritable log warns without replacing the original result.
