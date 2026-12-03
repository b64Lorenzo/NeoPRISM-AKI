# CSV inventories, filename grouping and pipeline logging

These utilities are local inspection tools, not clinical adjudication. They do not infer units, operation boundaries, outcomes or verified patient/admission identity from field names or filenames.

## Persistent logging from startup

The following describes the existing pipeline logging contract. The CSV inventory update does not modify the logger or pipeline orchestration; verify this contract against the installed versions of those modules.

`logs/pipeline.log` is opened in append mode at command startup, before the pipeline XML is loaded. Pipeline API calls also log their own start. Records use readable UTC text:

```text
YYYY-MM-DDTHH:MM:SSZ|INFO|cli|command_started command=pipeline run=<invocation-id>
YYYY-MM-DDTHH:MM:SSZ|INFO|pipeline|pipeline_started run=<invocation-id>
YYYY-MM-DDTHH:MM:SSZ|INFO|pipeline|stage_started run=<invocation-id> stage=csv_header
YYYY-MM-DDTHH:MM:SSZ|INFO|pipeline|stage_completed run=<invocation-id> stage=csv_header
YYYY-MM-DDTHH:MM:SSZ|INFO|pipeline|pipeline_completed run=<invocation-id>
YYYY-MM-DDTHH:MM:SSZ|INFO|cli|command_completed command=pipeline run=<invocation-id>
```

A failed stage, nonzero return, invalid configuration or interruption gets a failure/interruption record rather than a false completion. Repeated invocations have distinct IDs; nested pipeline calls share their caller's ID. Existing history, including old JSON lines, is not rewritten. If the file cannot be written, a safe warning is printed and the original command result is preserved.

Only allowlisted structural metadata is persisted. Source paths, filenames, patient identifiers, field values and arbitrary exception messages are not copied from console output into this file. Console diagnostics remain separate and may reveal source names or error details; treat terminal transcripts as private. Logging starts after successful argument parsing, not for `--help` or argparse usage errors.

## Patient filename grouping

### Default `ref` policy

The default CSV inventory and shared patient-file grouping policy is `ref`, defined in `src/utils/patient_files.py`:

```text
ref_<patient-id>[_<file-part>].csv
```

Square brackets indicate an optional suffix, not literal filename characters.

| Filename | Filename family | Part |
|---|---|---:|
| `ref_13.csv` | `ref_13` | 0 |
| `ref_13_1.csv` | `ref_13` | 1 |
| `ref_13_2.csv` | `ref_13` | 2 |
| `ref_13_10.csv` | `ref_13` | 10 |
| `ref_13_100.csv` | `ref_13` | 100 |
| `ref_14.csv` | `ref_14` | 0 |
| `ref_0013.csv` | `ref_0013` | 0 |

The prefix `ref_` is case-sensitive; the `.csv` extension is case-insensitive. Patient IDs contain ASCII letters, digits or hyphens, but not underscores. Identifier spelling and leading zeros are preserved. An unsuffixed file is part `0`; explicit part numbers must be positive ASCII integers without leading zeros. There is no 99-part limit under `ref`.

Grouping is deterministic, independent of sibling or base-file availability. Missing base and intermediate parts are permitted. Invalid filenames (for example `ref_13_01.csv`, `ref_13_0.csv`, `ref_13_part1.csv`, `ref 13.csv` or `ref.csv`) raise an error under `ref`. Keep unrelated CSV files outside the selected input directories.

Families are scoped to their containing directory; identical identifiers in different directories are not merged. The returned family retains the `ref_` prefix.

Files within a family are processed in numerical part order (`0`, `1`, `2`, `10`, `100`), rather than lexicographical order. This applies to `group_patient_files()`, the header inventory and selected-field observation exports through the CLI. Logical record order within each file is preserved. File-part order is not proof of clinical chronological order; use timestamps for that purpose.

The default can be specified explicitly:

```bash
uv run python -m src.cli csv-header --input path/to/exports --grouping ref
```

### Legacy policies

| Policy | Behaviour |
|---|---|
| `ref` | Default deterministic filename convention described above. |
| `conservative` | Recognises explicit `_partN` or `_part_N` shards only. Bare numeric suffixes remain literal. |
| `numbered` | Also recognises unpadded `_1` through `_99` when a base file exists or at least two eligible numbered siblings share the base. |

Both legacy policies preserve the spelling of explicit part numbers, including padding. Explicit markers are case-sensitive. Nested explicit bases are reserved longest-first without recursively flattening different families. Legacy groups retain lexicographical file ordering. Under `conservative`, `ref_13.csv` and `ref_13_1.csv` remain separate families.

Select legacy policies only when appropriate for a confirmed alternative export convention:

```bash
uv run python -m src.cli csv-header --input path/to/exports --grouping conservative
uv run python -m src.cli csv-header --input path/to/exports --grouping numbered
```

The `numbered` policy retains sibling/base-file inference and can conflate identifiers if used for the wrong convention.

### Downstream configuration

Use the same intended policy throughout inventory and parameter extraction. The target extraction INI setting is:

```ini
[settings]
file_grouping = ref
```

Before using this setting, verify that the extraction configuration parser accepts `ref` and forwards it to the shared grouping utility. Existing configuration values explicitly selecting a legacy policy do not automatically change. The updated CSV inventory files do not themselves migrate downstream configuration parsers.

For direct Python calls to `write_field_reports()`, pass `grouping="ref"` to apply filename validation and numerical family ordering. Omitting that optional argument retains the general field-reader API's filename-independent discovery order.

Do not silently rename raw files to force grouping.

The previously reported **480 filename families is provisional**, not a verified patient denominator. No new cohort count is claimed here. Regenerate reports for explicitly chosen inputs and reconcile the result with an authoritative identity/admission mapping. Use a fresh output directory when changing grouping policy so prior extraction/model artifacts are not mistaken for the new population.

## Header-only command

```bash
uv run python -m src.cli csv-header \
  --input path/to/exports \
  --output-dir results/csv_header
```

The default grouping policy is `ref`; `--grouping ref` may be added explicitly. Without field selections or `--event-reports`, only bounded first logical records are inspected. Quoted newlines in headers and tab-separated headers containing commas are supported. Data rows are not scanned. The default outputs are:

- `header_inventory.csv`: source input, relative filename, convention-based family/part, one-based column position and exact header.
- `header_summary.md`: files, filename-family counts, ordered schemas, header presence and the existing Epic-class index. Other vendors' headers remain in the inventory; no clinical timing is inferred.

Legacy hardcoded event scans are no longer automatic. `--event-reports` explicitly requests the older Epic event/patient report files and reads rows; prefer the general field selector below for new work.

## Selected fields: CSV reports and individual Markdown summaries

```bash
uv run python -m src.cli csv-header \
  --input path/to/exports \
  --output-dir results/csv_header \
  --field epic.EVENTS.EVENT \
  --field epic.INGREEP.AN_PROC_NAME
```

`--fields` is an alias and accepts several names. Matching is literal and case-sensitive, without vendor restrictions or numeric/category coercion. Blank field selections and duplicate requested names are rejected; duplicate source-column names are retained as separate positions. Quote field names containing spaces. A requested field that is absent from all inputs still receives a Markdown summary and a row in `field_summary.csv`.

In addition to the header reports, explicit selections write:

| File | Contents |
|---|---|
| `field_summary.csv` | Per requested field: files with/without the header, column occurrences, observation slots, empty cells, unavailable short-row cells, distinct values. |
| `field_values.csv` | **Every** distinct literal value, its occurrence count and distinct CSV-file count. No top-N truncation. |
| `field_observations.csv` | **Every** selected observation slot, including duplicates, with input ordinal, relative filename, one-based data-record ordinal, column position, field, literal value and `cell_present`. |
| `field_<source-field>_summary.md` | One individual Markdown summary per requested field: availability, cell counts and the complete distinct-value frequency table. |

For the two fields in the example, the output directory contains:

```text
results/csv_header/
├── header_inventory.csv
├── header_summary.md
├── field_summary.csv
├── field_values.csv
├── field_observations.csv
├── field_epic.EVENTS.EVENT_summary.md
└── field_epic.INGREEP.AN_PROC_NAME_summary.md
```

### Individual Markdown summaries

Each selected field receives its own Markdown report automatically; no additional flag, parameter definition or vendor-specific list is required.

The overview includes files scanned, files with/without the field, matching column positions, observation slots, present/nonempty/empty cells, unavailable cells, and distinct present/nonempty values.

The distinct-value table contains **every present literal value**, its occurrence count, distinct CSV-file count, and percentage share of present cells. Values are ordered by decreasing occurrence count, with literal value order breaking ties. Empty strings are included in the denominator; unavailable cells are excluded. Percentages are rounded to two decimal places. Counts refer to cells and files, not unique patients.

Values are quoted and escaped for display. A field without present values receives an explicit empty-result message.

Ordinary safe field names appear directly in `field_<source-field>_summary.md`. Other names (including names with spaces, unsupported characters, excessive length or case-insensitive conflicts within a selection) use a sanitized stem and a hash suffix. The original source field is retained inside the report. The generated filenames are listed in `header_summary.md`.

The Markdown reports reuse the statistics collected during CSV processing, with no additional data scan per report. High-cardinality fields may produce large reports.

### Literal values and missing cells


An absent column contributes to `files_without_field`, not a fabricated observation. A short row has `cell_present=false`; a present empty string has `cell_present=true` and contributes to empty-value counts. Whitespace, case, `NA`, `nan`, numeric-looking codes and formula-looking strings remain literal. Nonempty means the string is not exactly empty; missing-value tokens and whitespace-only strings are not interpreted as clinical missingness. Distinct-value counts include present empty strings but exclude unavailable cells. Record ordinals count logical CSV records, not physical lines or patients.

Rows stream into the full observation export; frequency bookkeeping scales with distinct field/value and field/value/file combinations. Encoding is UTF-8/BOM by default, with a streaming UTF-8 validation pass and CP1252 fallback, including non-UTF-8 values late in a file. This extra pass is used only for explicitly selected data fields; header-only mode still reads no data records. Mixed encodings within one file are not supported.

**Privacy:** all CSV and Markdown outputs are deliberately unsuppressed local inventories, unlike aggregate model cohort reports. Filenames and selected values may identify patients or contain clinical details. Individual field summaries omit dedicated patient filenames, but literal values may still identify patients. Keep all reports private and outside Git; apply your approved retention/access policy. CSV quoting does not neutralize spreadsheet formulas: do not open untrusted raw-value exports in a spreadsheet that executes formulas. Literal preservation is intentional.

## Optional legacy event reports

Use `--event-reports` when the specialised patient-family event inventory is needed. It can be combined with any general field selection.

```bash
uv run python -m src.cli csv-header \\
  --input path/to/exports \\
  --output-dir results/csv_header \\
  --fields epic.EVENTS.EVENT epic.INGREEP.AN_PROC_NAME \\
  --event-reports
```

This adds `event_values.csv`, `event_values_summary.md` and `patient_events.csv`. The legacy reader recognises `epic.EVENTS.EVENT` and `epic.EVENT.name` using normalised field-name matching. It strips surrounding whitespace from values and excludes recognised missing tokens (empty, `na`, `n/a`, `null`, `none`, `nan`), unlike the general field inventory.

Patient-level counts use the selected filename grouping policy; duplicate family identifiers across directories cause the legacy event report to raise an error rather than merge records. The legacy reader does not guarantee independent handling of duplicate source-column names and uses sample-based encoding/dialect detection.

General selected-field reports are preferred for exact-value inspection. The specialised event reports are intended for nonmissing event counts and filename-family aggregation. Neither infers clinical phases.

## Optional XML pipeline step

Once the XML schema and pipeline parser support `ref`, place `csvHeader` first within `preprocessing`:

```xml
<preprocessing>
  <csvHeader run="false" outputDir="../results/csv_header"
             grouping="ref">
    <input>../data/exports</input>
    <field>epic.EVENTS.EVENT</field>
    <field>epic.INGREEP.AN_PROC_NAME</field>
  </csvHeader>
  <!-- extraction, plotting and inputsModel follow, if configured -->
</preprocessing>
```

Set `run="true"` to execute it. Omit all `field` entries for header-only inspection, provided legacy event reports are not enabled. Each field entry produces an individual Markdown summary when the pipeline invokes the updated CSV header runner with the selected fields. Paths are relative to the XML file; the stage has independent inputs/output and does not require extraction or model execution. An omitted or disabled step does not read its inputs or create reports. Verify that `config/pipeline.xsd`, `config/pipeline.example.xml` and the pipeline configuration parser accept `ref` alongside the two legacy policies, use the intended default, and forward the grouping and field selections to the runner. These files were not included in the CSV inventory update. Existing local/active XML files are not automatically rewritten or enabled.

Whitespace inside `<field>` is literal, including leading and trailing spaces; keep names inline unless that whitespace is part of the actual header. The schema should preserve these strings rather than normalizing them as tokens; verify that behaviour in the installed schema and parser.

## Report publication and input protection

All report targets, including dynamically named field Markdown reports, are preflighted for input collisions (including hardlinks) and symbolic-link destinations. CLI report generation is staged before publishing, so a parsing failure preserves the previous reports. Publication replaces files individually: use a trusted, single-writer output directory; there is no cross-process lock or whole-report-set transaction guarantee. Header-only reruns retain old value reports unchanged. The summary explicitly notes when selected-field reports were not refreshed and lists the files generated by the current invocation. Selecting fewer fields does not delete previously generated Markdown reports; use fresh output directories to avoid confusing old and new results.

Explicit inputs within the report output directory are refused before automatic output-directory exclusion can hide them. A parent input directory may contain the output subdirectory for normal reruns, but do not separately name files/directories from that output subtree as inputs. This prevents an explicitly supplied input from being overwritten as a generated report.
