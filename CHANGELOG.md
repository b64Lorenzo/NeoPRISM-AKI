# Changelog

Project releases use `vX.Y.Z` tags. See [the release process](docs/release-process.md).


## [0.9.1] — 2026-12-07

### Added

- Support provisional binary AKI labels when no creatinine criterion window is configured; stricter evidence-derived labels still require an explicit window.

### Changed

- Remove small-cell suppression from cohort summaries, input-builder summaries, classification metrics, and plots. Reports now include exact aggregate counts, supports, missingness and observed categories; cohort summary schema is version 3.
- Keep mortality as unknown unless source evidence establishes the configured outcome horizon. `q_umcg_aki_marco.adm_deceased` remains a candidate field, not a verified postoperative 30-day endpoint.
- Clarify that provisional binary creatinine labels can omit `window_hours` and do not establish adequate follow-up or a strict negative label.

### Fixed

- Exclude creatinine measurements at or after a verified death time when deriving provisional binary AKI labels, so post-mortem values cannot determine the target.
- Respect a reviewed renal-follow-up end when selecting provisional binary creatinine observations, without treating that cutoff alone as adequate evidence for a strict negative.

### Safety and scope

- Identifier-like feature columns and patient-level records remain excluded from cohort summaries. Split artifacts contain patient identifiers and require restricted handling.
- Verification uses synthetic fixtures only; no patient/cohort records or local clinical mappings are included.

## [0.9.0] — 2026-12-05

### Changed

- Treat a final positive, unpadded `_<number>` as a CSV file-part suffix. `ref_12_1.csv` now belongs to patient `12`, part 1; explicit `_partN` and `_part_N` spellings remain supported. Parsing remains deterministic and does not infer from sibling files.

### Breaking change and migration

- A bare filename whose literal patient ID ends in a numeric component is now interpreted as a part of the preceding ID. Such IDs need a separate approved naming/mapping convention. Review existing clinical mappings and prior outputs before reuse; after identity reconciliation, regenerate reports and extractions in fresh destinations. No patient data or local mappings are included.

### Documentation

- Update filename grammar, migration guidance, CSV-header help and the XML example for numeric part suffixes.

## [0.8.0] — 2026-12-05

### Added

- Add operation-aware renal assessment and independently recorded AKI, mortality and favourable-outcome targets. Reviewed evidence keeps unknown outcomes distinct from negatives and allows confirmed AKI when maximum severity is not yet known.
- Add explicit clinical creatinine mapping, units, baseline and ascertainment settings, plus operation-keyed evidence for reviewed renal follow-up, survival and death.

### Changed

- Restrict filename grouping to explicit shard markers `ref_<patient-id>[_partN|_part_N].csv`; bare numeric suffixes remain part of the patient ID. Remove the legacy `conservative` and `numbered` CLI, INI and XML policies; existing configurations using those policies must migrate to `ref`.
- Keep `mortality_window_hours` unset unless a study protocol selects a horizon. A 72-hour horizon is an optional study choice, not a validation established by the cited NIDDK workshop report.

### Safety and scope

- Automatic renal assessment remains creatinine-only; it does not implement urine-output or renal-replacement-therapy criteria and introduces no clinical validation, calibration or decision-support claim.
- Apply five-count disclosure suppression to input-builder and classifier outputs. Withhold mutually exclusive target counts together when any category is below five; with multiple operation groups, suppress all population, missingness and outcome counts because overlap can reveal small intersections. Withhold classifier split/exclusion totals together when any linked group is small, and suppress the full validation metric/confusion/ROC report when any confusion-matrix cell is below five. Cohort summaries withhold exact feature counts; aggregate output is not de-identification.
- Refuse input-builder mode/label switches when conflicting patient-level tables remain, and remove stale target-specific validation plot files when generating a new report.
- Verification uses synthetic fixtures only. No patient/cohort records, generated patient outputs or local clinical mappings are included.

### Documentation

- Reconcile setup, configuration, labels, extraction and model documentation with the implemented research-only behavior and explicit evidence requirements.

## [0.7.2] — 2026-12-03

### Fixed

- Complete the migration to the deterministic `ref_<patient-id>[_<file-part>].csv` filename convention introduced in v0.7.1 across CSV inventories, parameter extraction and XML pipeline configuration.
- Extend the parameter extraction INI parser to accept `ref` alongside the existing `conservative` and `numbered` grouping policies.
- Reconcile XML pipeline configuration validation and `pipeline.xsd` with the shared filename grouping policies.
- Align internal patient-family identification with the shared default grouping policy defined in `src/utils/patient_files.py`.
- Preserve numerical file-part ordering throughout parameter extraction, ensuring that multipart exports are processed in the correct part sequence.
- Prevent export-level extraction caused by inconsistent default grouping policies between CSV inspection and parameter extraction when using the corrected default configuration.
- Preserve existing admission-consistency checks and explicitly selected legacy grouping policies.
- Clarify availability and value heatmap denominators by reporting the number of displayed identifiers separately from the total number of selected extracted identifiers.

### Changed

- Set `ref` as the default grouping policy across the CSV inventory and parameter extraction runtime configuration.
- Update `config/parameters.example.ini` to use `file_grouping = ref`.
- Update `config/pipeline.example.xml` to use `grouping="ref"` for CSV inspection.
- Extend `config/pipeline.xsd` to support all three filename grouping policies.
- Clarify the role of `max_patients` in plotting configuration as a display limit rather than a verified cohort size.
- Update preprocessing documentation, configuration examples and migration instructions to ensure consistent filename-family identification across pipeline stages.

### Testing and verification

- Add synthetic end-to-end regression coverage for multipart patient files, missing initial files, numerical file-part ordering, filename-family identification, parameter extraction, availability plotting and model-input preparation.
- Verify that multiple CSV exports belonging to the same filename family produce a single family-level extracted identifier.
- Verify consistency between CSV inventory filename-family counts and parameter extraction summary counts for synthetic fixtures.
- Preserve individual Markdown summaries for arbitrary selected CSV fields, including complete distinct-value frequencies and field availability statistics.
- Update existing synthetic fixtures to explicitly select their intended legacy grouping policies where necessary.
- Preserve regression coverage for XML validation, configuration parsing, operation-aware extraction and admission-consistency checks.

### Safety and migration

- Existing active XML and INI configuration files are not automatically modified. Set `file_grouping = ref` in the active parameter extraction configuration and use the matching grouping policy in XML inventory stages.
- Regenerate CSV inventories, parameter extraction results, plots and model-input artifacts in fresh output directories to prevent contamination by stale export-level outputs.
- Reconcile regenerated filename-family identifiers with authoritative clinical identity and admission mappings before interpreting them as independent patients.
- Reconcile clinical outcome labels with corrected family identifiers before rebuilding labelled model matrices or retraining models.
- Distinguish raw CSV export counts, filename-family counts, extracted identifier counts and displayed plotting subsets.
- Keep generated patient-level outputs, raw clinical field inventories and local clinical mappings outside Git.

### Documentation

- Update [CSV inventories and logging](docs/csv-inventory-and-logging.md) to describe the completed filename-grouping migration.
- Update configuration and preprocessing documentation to clarify family-level extraction, numerical file-part ordering and plotting display limits.
- Document the requirement to regenerate and reconcile downstream artifacts following grouping-policy changes.

No verified clinical cohort count, clinical validation, calibration or decision-support claim is introduced by this release.


## [0.7.1] — 2026-12-03

### Added

- Add deterministic patient filename grouping using the `ref_<patient-id>[_<file-part>].csv` convention, independently of base-file or sibling-file availability.
- Generate individual Markdown summaries for arbitrary CSV fields selected through `--field` or `--fields`, without requiring hardcoded parameter definitions or vendor-specific naming conventions.
- Include complete distinct-value frequency tables, occurrence counts, distinct CSV-file counts, percentage shares and field availability statistics in individual Markdown reports.
- Support file-part numbers greater than 99 and filename families with missing initial or intermediate file parts.
- Automatically generate safe Markdown report filenames for source fields containing special characters, long names or case-insensitive naming conflicts.

### Changed

- Set `ref` as the default filename grouping policy for CSV inventories, while retaining explicit `conservative` and `numbered` legacy policies.
- Centralise the default grouping policy, supported policies and filename validation in `src/utils/patient_files.py`.
- Assign part `0` to unsuffixed patient files and preserve leading zeros in patient identifiers.
- Order patient file parts numerically rather than lexicographically across patient groups, header inventories and CLI-generated selected-field observation exports.
- Extend staged report generation and report-target validation to dynamically generated Markdown summaries.
- Update CSV inventory and logging documentation to describe the new naming convention, selected-field Markdown reports and migration requirements.

### Fixed

- Prevent incorrect filename-family identification when numbered file parts are supplied independently of their base file.
- Prevent incorrect ordering of multi-digit file parts, such as `_10` appearing before `_2`.
- Keep filename grouping consistent across header inventories and specialised patient-level event reports.
- Preserve literal field values, duplicate source-column positions and the distinction between absent columns, present empty strings and unavailable short-row cells.

### Safety and migration

- The `ref` policy rejects filenames that do not conform to the specified naming convention. Patient identifiers may contain ASCII letters, digits and hyphens; explicit file-part numbers must be positive integers without leading zeros.
- Identical filename families in different source directories remain separate. Filename-family counts do not constitute verified patient or admission counts.
- Regenerate inventories and downstream artifacts when changing the grouping policy. Use fresh output directories to avoid mixing results from different grouping conventions.
- Existing active XML and INI configurations are not automatically migrated. Verify that configuration schemas and parsers accept `ref` before enabling it in downstream pipeline stages.
- Individual Markdown summaries contain unsuppressed source values and may expose sensitive clinical information. Keep all generated patient inventories outside Git and within approved storage locations.
- Previously generated reports are retained unless explicitly replaced by a subsequent invocation.

### Documentation and verification

- Update [CSV inventories and logging](docs/csv-inventory-and-logging.md) to document deterministic grouping, numerical file-part ordering, arbitrary field selection, individual Markdown summaries and report-publication safeguards.
- Validate the updated CSV inventory modules using synthetic fixtures, including filename parsing, numerical ordering, field availability, distinct-value frequencies, encoding fallback, legacy grouping compatibility and input-overwrite protection.
- No clinical validation, verified cohort count or decision-support claim is introduced.


## [0.7.0] — 2026-12-03

### Added

- Append privacy-allowlisted UTC command and pipeline lifecycle records from startup, before configuration loading, through stage progress, success, failure and interruption; correlate records with an invocation ID while preserving existing log history.
- Add an optional, disabled-by-default `csvHeader` XML stage before extraction, reusing the standalone CSV inspection command with independent inputs/output and exact field selections.
- Export selected-field coverage summaries, complete distinct values/frequencies and full positional observations with source provenance. Field selection explicitly opts into reading rows; reports preserve literal strings and duplicate source-column positions.

### Changed

- Default filename grouping is conservative: bare numeric suffixes such as `ref_13` and `ref_14` remain distinct even when a base file exists. Explicit `_partN`/`_part_N` markers identify shards; externally confirmed legacy numbered exports require `grouping="numbered"` or INI `file_grouping = numbered`.
- Header-only inspection no longer automatically scans event rows. Use explicit `--field` selections, or `--event-reports` for the legacy event reports. Filename-family totals are not verified patient denominators; regenerate and reconcile previous provisional counts when changing grouping policy.

### Fixed

- Refuse explicitly supplied inputs inside the report output subtree before discovery can hide them and allow an input to be overwritten. Preflight report/input hardlinks and symlinked targets, and stage generation before publication.
- Preserve leading/trailing whitespace in exact XML field names, including schema identity constraints, instead of selecting a different normalized column.
- Record command failure and return an error status for INI parser errors, including duplicate sections/options, rather than leaving only a startup record.
- Detect non-UTF-8 values late in selected input files before CP1252 fallback, and distinguish absent columns, present empty values and unavailable short-row cells.

### Safety and migration

- Review the naming convention before opting into legacy grouping, and use a fresh extraction output directory when changing the policy. Existing active XML/INI settings are not automatically rewritten or enabled.
- Selected-value inventories are private, unsuppressed raw-data products; they are not de-identified cohort summaries. Keep them out of Git and do not open untrusted formula-looking values in execution-enabled spreadsheets.
- Verification uses synthetic fixtures only. No clinical validation or cohort count is claimed. See [CSV inventories and logging](docs/csv-inventory-and-logging.md) for the controls and single-writer publication assumptions.

## [0.6.0] — 2026-12-03

### Added

- Propagate reviewed `aki_evidence` tags (`scr`, `urine_output`, `either`, `both`, `unknown`) from the label CSV into model matrices; add opt-in CLI/XML cohort filters with an `all` default. Evidence is not inferred from raw measurement presence or field names.
- Write aggregate-only `cohort_summary.json` reports for binary AKI labels and KDIGO stages, with identifier-like features excluded, categorical small-cell/high-cardinality suppression, and numeric-statistic suppression below five observations.
- Write self-contained validation ROC/AUROC HTML and metrics from continuous held-out validation scores. Multiclass targets use one-vs-rest curves and macro AUROC over defined classes; perceptron scores are identified as uncalibrated decision scores.
- Extend the patient-level Rosenblatt workflow to `aki_stage` using four independent one-vs-rest binary models while keeping the low-level course update binary.

### Changed

- Write new `pipeline.log` entries in Solar Twin-style readable text: a UTC timestamp, level, component and event followed by allowlisted `key=value` details, without JSON braces or quoted keys. Existing log history is preserved.

### Safety and scope

- Automated verification uses synthetic fixtures only. Summaries and model metrics do not establish clinical validity, calibration, or decision-support suitability.

### Fixed

- Exclude recognizable camelCase identifier aliases from cohort summaries as well as snake_case names.
- Reject Rosenblatt artifacts that use evidence, identifiers or outcomes as predictors before writing predictions.
- Require explicit class-column mapping for truncated ROC score matrices and scores for every observed validation class, avoiding silently incorrect AUROC.
- Preserve single-pass truth iterators when confusion-matrix and ROC reports share them.
- Preserve the public `src.*` import namespace in built wheels and source distributions, so the installed `python -m src.cli` entry point works outside a source checkout. Exclude test packages and non-code data from wheels.
- Require `views/.generated-views.json` ownership and unchanged digests before reusing or cleaning view files. Refuse manual files, edited outputs and unmarked legacy views before canonical writes; move legacy `views` aside and regenerate, or use a new output directory.
- Reconcile generated analysis views to the current operation and patient set on extraction reruns, preventing stale rows from entering downstream per-operation matrices.
- Reject symlinked operation-view paths/output files and paths resolving outside the configured output root before cleanup or writing.
- Apply intraoperative cutoffs relative to each operation's recorded start when building `postoperative_mode = each` inputs; reject missing operation starts when the cutoff is configured.

### Documentation and verification

- Clarify `operations.csv` as the operation-window source, document the legacy summary fallback and cutoff clock, and warn that terminal exception text may contain source identifiers even though persistent log fields are allowlisted.
- Add synthetic integration coverage for CLI and admission-conflict log producers, stale-view reconciliation, and per-operation cutoff behavior.

## [0.5.0] — 2026-12-02

### Added

- Operation-aware multi-operation extraction with canonical operation metadata, independent/combined views, per-operation model-input tables, and operation-keyed AKI label sidecars.
- Provider-agnostic configured source and boundary fields. Parameter headers such as `q_umcg_aki_marco.adm_deceased` are supported when explicitly mapped in the parameter INI.
- Persistent JSONL failure records at `logs/pipeline.log`, with event-specific allowlists for CLI and admission-conflict metadata; no patient identifiers or raw clinical timestamps are recorded.

### Changed

- Keep binary outcomes distinct from ordinal KDIGO stages, preserve unknown operation-level assessments, and aggregate combined labels conservatively.
- Operation duration is summed over operative intervals rather than spanning inter-operation gaps; dashboards and extraction views retain operation identity.

### Safety and scope

- Verification uses synthetic fixtures only. No clinical validation or decision-support claim is added.

## [0.4.0] — 2026-11-26

### Added

- Real local Ray worker execution for MLP, hard multi-output perceptron and multinomial logistic-regression training, with explicit CPU resources, task timeout, failure propagation and owned-runtime cleanup. Saved-model prediction remains independent of Ray.
- A genuine multiclass multi-output perceptron with sequential mistake updates, raw class scores and portable JSON artifacts; it does not expose probabilities.
- Strict model INI profiles with configurable hidden widths, different activation functions per hidden layer, initialization, optimization and Ray settings. Include a fully commented example and configuration guide.
- CLI config/profile selection and XML-relative model INI references. Enabled model INIs are preflighted before preprocessing; disabled references are not opened. Existing flag-only/inline workflows remain supported and use Ray.
- Synthetic numerical, serialization, configuration, real-worker, CLI/XML and runtime-independent inference coverage. Preserve the course-aligned Rosenblatt algorithm and research-only safeguards.

## [0.3.0] — 2026-11-26

### Changed

- Match the Rosenblatt numerical trainer to `nnci-course-python` commit `be038b430b599df713ee9de01ef54290306d1671`: zero initialization, fixed example order, per-coordinate `y*x/N` updates, per-pattern embedding strengths, and strict positive-margin convergence independent of the update threshold.
- Default to homogeneous training; expose `--clamped` / XML `clamped` for explicit constant-input augmentation using denominator N+1. Remove custom Rosenblatt learning-rate overrides and accept any finite update threshold, matching the reference.
- Keep schema-version-1 saved-model inference compatible. Retraining intentionally differs from the earlier always-biased, shuffled adaptation; document migration and distinguish update-threshold violations from convergence diagnostics.
- Add exact reference-oracle comparisons and synthetic CSV/CLI/XML integration coverage. No patient data processed by verification.

## [0.2.0] — 2026-11-24

Adds additional model families and an optional XML-configured pipeline.

### Added

- Multinomial logistic-regression and multilayer-perceptron training/prediction workflows, with explicit target selection and shared evaluation reports.
- XML pipeline configuration, schema validation, deterministic planning, and execution for preprocessing and model stages.
- Support for using the explicit `aki_stage` target with the new classifiers.

### Changed

- Share model-data and evaluation helpers across classifiers and streamline the Rosenblatt perceptron implementation.
- Add synthetic regression coverage for model, CLI, numerical-failure, and XML-pipeline behavior.

### Safety and scope

- No patient/cohort records or local clinical mappings are included in this release; automated tests use synthetic fixtures.
- Research software only; this release adds no clinical validation, calibration, or decision-support claims.

## [0.1.0] — 2026-11-23

First tagged research-framework release.

### Added

- Configurable, phase-aware perioperative parameter extraction and missingness plots.
- Patient-level model-input workflow and a binary Rosenblatt perceptron baseline.
- NeoPRISM-AKI identity assets, workflow illustration, and a documented release convention.

### Safety and scope

- Training requires a clinically reviewed label CSV; missing observations are not converted into negative labels.
- This release is research software only. It is not clinically validated and is not for clinical decision-making.
