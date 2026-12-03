# CSV inventories, filename grouping and pipeline logging

These utilities are local inspection tools, not clinical adjudication. They do not infer units, operation boundaries, outcomes or patient identity from field names.

## Persistent logging from startup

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

## Conservative filename grouping

The default `conservative` policy leaves bare numeric suffixes alone:

- `ref_13.csv` and `ref_14.csv` are separate, even if `ref.csv` exists.
- `ref 13.csv` and `ref 14.csv` are likewise separate.
- Explicit `ref_part1.csv` / `ref_part_2.csv` are shard syntax for `ref`; padding in explicit part numbers is preserved.
- Padded identifiers such as `ref_01.csv` remain literal identifiers.
- Identical basenames in different source directories are never merged.

Explicit markers are case-sensitive. Nested explicit bases are reserved longest-first, without recursively flattening different families. These rules describe a filename convention, not proof that records concern the same patient or admission.

For an externally confirmed legacy export convention, opt into `numbered`:

```bash
uv run python -m src.cli csv-header --input path/to/exports --grouping numbered
```

Parameter extraction uses the same policy from its own INI:

```ini
[settings]
file_grouping = conservative
```

Change it to `numbered` only after confirming that unpadded `_1` through `_99` suffixes really are export parts. That mode deliberately retains the old sibling/base-file inference; it can still conflate identifiers if applied to the wrong naming convention. Set the intended policy independently for each inventory/extraction stage. Do not silently rename raw files to force grouping.

The previously reported **480 filename families is provisional**, not a verified patient denominator. No new cohort count is claimed here. Regenerate reports for explicitly chosen inputs and reconcile the result with an authoritative identity/admission mapping. Use a fresh output directory when changing grouping policy so prior extraction/model artifacts are not mistaken for the new population.

## Header-only command

```bash
uv run python -m src.cli csv-header \
  --input path/to/exports \
  --output-dir results/csv_header
```

Without field selections, only bounded first logical records are inspected. Quoted newlines in headers and tab-separated headers containing commas are supported. Data rows are not scanned. The default outputs are:

- `header_inventory.csv`: source input, relative filename, convention-based family/part, one-based column position and exact header.
- `header_summary.md`: files, filename-family counts, ordered schemas, header presence and the existing Epic-class index. Other vendors' headers remain in the inventory; no clinical timing is inferred.

Legacy hardcoded event scans are no longer automatic. `--event-reports` explicitly requests the older Epic event/patient report files and reads rows; prefer the general field selector below for new work.

## Selected fields: summary, distinct values and full observations

```bash
uv run python -m src.cli csv-header \
  --input path/to/exports \
  --output-dir results/csv_header \
  --field epic.EVENTS.EVENT \
  --field epic.INGREEP.AN_PROC_NAME
```

`--fields` is an alias and accepts several names. Matching is literal and case-sensitive, without vendor restrictions or numeric/category coercion. Duplicate requested names are rejected; duplicate source-column names are retained as separate positions.

In addition to the header reports, explicit selections write:

| File | Contents |
|---|---|
| `field_summary.csv` | Per requested field: files with/without the header, column occurrences, observation slots, empty cells, unavailable short-row cells, distinct values. |
| `field_values.csv` | **Every** distinct literal value, its occurrence count and distinct CSV-file count. No top-N truncation. |
| `field_observations.csv` | **Every** selected observation slot, including duplicates, with input ordinal, relative filename, one-based data-record ordinal, column position, field, literal value and `cell_present`. |

An absent column contributes to `files_without_field`, not a fabricated observation. A short row has `cell_present=false`; a present empty string has `cell_present=true` and contributes to empty-value counts. Whitespace, case, `NA`, `nan`, numeric-looking codes and formula-looking strings remain literal. Distinct-value counts include present empty strings but exclude unavailable cells. Record ordinals count logical CSV records, not physical lines or patients.

Rows stream into the full observation export; frequency bookkeeping scales with distinct field/value and field/value/file combinations. Encoding is UTF-8/BOM by default, with a streaming UTF-8 validation pass and CP1252 fallback, including non-UTF-8 values late in a file. This extra pass is used only for explicitly selected data fields; header-only mode still reads no data records. Mixed encodings within one file are not supported.

**Privacy:** these are deliberately unsuppressed local inventories, unlike aggregate model cohort reports. Filenames and selected values may identify patients or contain clinical details. Keep them private and outside Git; apply your approved retention/access policy. CSV quoting does not neutralize spreadsheet formulas: do not open untrusted raw-value exports in a spreadsheet that executes formulas. Literal preservation is intentional.

## Optional XML pipeline step

Place `csvHeader` first within `preprocessing`:

```xml
<preprocessing>
  <csvHeader run="false" outputDir="../results/csv_header"
             grouping="conservative">
    <input>../data/exports</input>
    <field>epic.EVENTS.EVENT</field>
    <field>epic.INGREEP.AN_PROC_NAME</field>
  </csvHeader>
  <!-- extraction, plotting and inputsModel follow, if configured -->
</preprocessing>
```

Set `run="true"` to execute it. Omit all `field` entries for header-only inspection. Paths are relative to the XML file; the stage has independent inputs/output and does not require extraction or model execution. An omitted or disabled step does not read its inputs or create reports. The authoritative `config/pipeline.xsd` and safe `config/pipeline.example.xml` describe the same contract. Existing local/active XML files are not automatically rewritten or enabled.

Whitespace inside `<field>` is literal, including leading and trailing spaces; keep names inline unless that whitespace is part of the actual header. The schema preserves these strings rather than normalizing them as tokens.

All report targets are preflighted for input collisions (including hardlinks) and symbolic-link destinations. Generation is staged before publishing, so a parsing failure preserves the previous reports. Publication replaces files individually: use a trusted, single-writer output directory; there is no cross-process lock or whole-report-set transaction guarantee. Header-only reruns retain old value reports unchanged and explicitly say they were not refreshed. The summary lists which files this invocation generated.

Explicit inputs within the report output directory are refused before automatic output-directory exclusion can hide them. A parent input directory may contain the output subdirectory for normal reruns, but do not separately name files/directories from that output subtree as inputs. This prevents an explicitly supplied input from being overwritten as a generated report.
