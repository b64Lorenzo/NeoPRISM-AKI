# 5 · Maintenance

[Overview](../README.md) → [Preprocessing](preprocessing.md) → [Inputs & outcomes](inputs-and-outcomes.md) → [Modeling](modeling.md) → **Automate & maintain**

## XML orchestration

XML optionally sequences the existing INI-backed stages; it introduces no separate clinical catalog. Start from the disabled [`pipeline.example.xml`](../config/pipeline.example.xml), review every referenced file and enable only intended `run` flags. The active local `config/pipeline.xml` may differ; never assume it is disabled.

```bash
uv run python -m src.cli pipeline --config path/to/reviewed-pipeline.xml
```

```mermaid
flowchart LR
  V["Validate XML + enabled model INIs"] --> H["Optional CSV inventory"]
  H --> E["Optional extraction"]
  E --> P["Optional plotting"]
  P --> I["Optional input builder"]
  I --> M["Enabled models in declared order"]
```

Stages are optional and have independent paths: they do not inherit one another's inputs/outputs. Supply a model `inputMatrix` even when preprocessing creates it. `inputsModel unlabeled=true` affects only the builder, not training requirements.

### Structure, paths and preflight

Root is unnamespaced `<pipelineConfiguration>`, with optional singleton `<preprocessing>` then `<models>`. Preprocessing children are ordered `csvHeader`, `extraction`, `plotting`, `inputsModel`. Models require unique `id`, registered `type`, matrix/output/target, ordered features, split and options. Booleans are `true`, `false`, `1`, `0`; omitted `run` is false.

This **disabled** snippet is intended for a file in `config/`:

```xml
<pipelineConfiguration>
  <models>
    <model id="baseline" type="logistic_regression" run="false">
      <inputMatrix>../results/inputsModel/patients_labeled.csv</inputMatrix>
      <outputDir>../results/models/logistic</outputDir>
      <targetColumn>aki_label</targetColumn>
      <features>
        <column>preoperative/age</column>
        <column>preoperative/bmi</column>
      </features>
      <split trainFraction="0.8" seed="2026"/>
      <options>
        <option name="config" value="models.example.ini"/>
        <option name="profile" value="logistic_regression"/>
      </options>
    </model>
  </models>
</pipelineConfiguration>
```

| Path owner | Relative resolution |
|---|---|
| XML stage/model paths | XML directory; absolute paths remain absolute |
| Input-builder and plotting INI path values | INI's parent's parent; normally repository root |
| Model INI `[ray] temp_directory` | Resolved model INI directory |
| CLI `--config` | Current working directory |

There is no XML cwd/environment/tilde expansion. Referenced INIs retain their own rules; moving a config file can therefore change its relative-path root.

First-operation selection requires matching extraction/input-builder INIs, not an XML-only switch. Point extraction at [`parameters.first.example.ini`](../config/parameters.first.example.ini) and the builder at a reviewed provisional/strict first template; connect their placeholder paths explicitly. For exploratory ordinal models, `<targetColumn>aki_observed_stage</targetColumn>` selects the observed target, not strict `aki_stage`. Keep all `run` flags false until the complete configuration is reviewed; no clinical INI is a documentation smoke test.

All XML structure/options validate before execution, including disabled entries, but disabled references are **not opened**. Enabled model INIs preflight before preprocessing; clinical-stage INIs are loaded when their stages run. Matrix existence is checked just before each model. Failure stops later work while earlier outputs remain: this is sequential, not transactional or sandboxed.

XML input is bounded (default 1 MiB), rejects DTDs and processing instructions, and does not fetch schemas or XInclude. [`pipeline.xsd`](../config/pipeline.xsd) is an editor aid, not a runtime dependency. Rosenblatt XML accepts `epochs`, `threshold`, `clamped`, with no learning-rate override. Other families use the [model INI/Ray contract](modeling.md#configuration-ownership-and-precedence).

### Registering a model

`load_config(path, registry=None)` returns immutable typed settings; `run_pipeline(path, registry=None)` executes them. `ModelRegistry.register(model_type, parse_options, handler)` binds strict option parsing and an execution handler. Parsers should reject unknown keys without data reads, output creation or model/filesystem side effects; those belong in enabled handlers. See [`registry.py`](../src/pipeline/registry.py).

## Code map

```mermaid
flowchart TD
  CLI["src.cli"] --> PRE["preprocessing: inventory / parameters / plotting / inputsModel"]
  CLI --> MODEL["models.run + classification"]
  CLI --> XML["pipeline.config + run + registry"]
  XML --> PRE
  XML --> MODEL
  PRE --> TL["timeline + derivation + operation_metadata"]
  PRE --> OUT["clinical_labels + label_strategy + outcomes"]
  MODEL --> DATA["data: split + train-only transforms"]
  MODEL --> RAY["ray_backend: one local fit task"]
  MODEL --> EVAL["evaluation: metrics / reports / cohort summary"]
```

| Area | Entry points / responsibility |
|---|---|
| CLI and lifecycle logs | [`src/cli.py`](../src/cli.py), [`utils/logger.py`](../src/utils/logger.py) |
| Deterministic identity | [`utils/patient_files.py`](../src/utils/patient_files.py) |
| Inventory and publication | [`preprocessing/csv_header/`](../src/preprocessing/csv_header) |
| Extraction and views | [`parameters/extractor.py`](../src/preprocessing/parameters/extractor.py), [`timeline.py`](../src/preprocessing/parameters/timeline.py), [`view_ownership.py`](../src/preprocessing/parameters/view_ownership.py) |
| Formula registry | [`parameters/derivation.py`](../src/preprocessing/parameters/derivation.py); [extension contract](preprocessing.md#deterministic-derived-values) |
| Matrices and clinical assumptions | [`inputsModel/`](../src/preprocessing/inputsModel), [`operation_metadata.py`](../src/preprocessing/operation_metadata.py) |
| Targets and leakage guards | [`models/contracts.py`](../src/models/contracts.py) |
| Split/transform and fit/inference | [`models/data.py`](../src/models/data.py), [`classification.py`](../src/models/classification.py) |
| Numerical kernels | [`neural_network/`](../src/models/neural_network), [`logistic_regression/`](../src/models/logistic_regression), [`multi_output_perceptron/`](../src/models/multi_output_perceptron), [`rosenblatt_perceptron/`](../src/models/rosenblatt_perceptron) |
| Local worker and evaluation | [`ray_backend.py`](../src/models/ray_backend.py), [`evaluation/`](../src/models/evaluation) |
| XML | [`pipeline/config.py`](../src/pipeline/config.py), [`run.py`](../src/pipeline/run.py), [`registry.py`](../src/pipeline/registry.py) |

Source links are checkout-relative so the guide follows its release archive rather than a stale branch snapshot. The v0.9.2 consolidation compared the v0.9.1 implementation at [`945366c`](https://github.com/b64Lorenzo/NeoPRISM-AKI/commit/945366ca61153f67409ae951c80730470ff00768), earlier committed guides and the local draft. Runtime algorithms were not changed.

### Logging and sensitive outputs

After successful argument parsing, `logs/pipeline.log` appends allowlisted lifecycle metadata with UTC time and invocation ID. Structured records exclude source paths, filenames, patient IDs, raw values and arbitrary exception text. Console diagnostics can still reveal sensitive details. An unwritable log warns without replacing the command result. Restrict console captures, splits, inventories, dashboards and Ray temporary files too; exact aggregate counts are not de-identification.

## Verification

Use synthetic fixtures only. Do not execute an active clinical XML/INI or read patient records to check documentation.

```bash
uv sync --group dev
uv lock --check
uv run python -m src.cli --help
uv run python -m pytest -q tests src/models/rosenblatt_perceptron/tests src/tests
uv build
```

The wheel includes runtime `src.*`, excluding tests, example configurations and clinical data. **GitHub source archives** retain the repository guides/examples; the Python build sdist is not a full repository bundle. Test a wheel from outside the checkout so an editable install cannot mask missing files.

For documentation changes, verify every local path/heading fragment, table, Mermaid block and documented CLI argument against the parser. Run only pure numerical or explicitly synthetic examples. Reproduce the [Rosenblatt figure](rosenblatt-perceptron.md#a-graph-from-the-real-kernel) and inspect the resulting SVG; diagrams illustrate software contracts, not patient findings. Recheck archive links after packaging.

### v0.10.0 migration and review

- `labels.assessment` is independent of `kind` and defaults to `provisional`. Earlier creatinine-derived ordinal workflows need explicit `assessment = strict`, a renal window and genuine reviewed `outcomes.evidence_csv` to preserve strict ascertainment. External adjudicated labels are not reinterpreted.
- Experimental provisional values stored under `aki_stage` are not clinical maximum-stage datasets. [Regenerate matrices and retrain artifacts](inputs-and-outcomes.md#migrating-earlier-experiments) using `aki_observed_stage`; never patch a saved target name to suggest equivalent evidence.
- Re-extract first-mode views with `independent`/`first`; validate operation-1 feature/outcome/cohort alignment, stale-view rejection, unknown first outcomes and no later-operation fallback. Lookback must preserve original phase/operation ownership and admission/reference provenance. Previous-postoperative references remain explicit opt-in.
- Parse all five new [study templates](inputs-and-outcomes.md#build-and-configuration-ownership) with the actual candidate loaders. Then exercise synthetic extraction/build and model train/save/load/predict paths, including partial/rare classes, guarded audit columns and unlabeled inference. Parser success alone verifies none of those end-to-end behaviors.
- Before release/tagging, give Lorenzo the changed paths, implementation decisions, **actual** final-candidate test results and remaining limitations for review. Do not treat a documentation helper's patch or source inspection as approval or full runtime verification. Keep patient-level data, local configurations and generated study outputs out of the release.

## Versioning and releases

Canonical version: `[project].version` in `pyproject.toml`, with the matching local package entry in `uv.lock`. Tags and GitHub Releases use `vX.Y.Z`. Pre-1.0 policy: **patch** for compatible fixes/documentation; **minor** for new capability or breaking CLI/config changes. Use 1.0 only after supported interfaces stabilize.

This repository currently publishes source-only releases, with no checked-in Actions release workflow or binary assets. Follow these gates:

1. Verify current `main`, permissions, clean task scope and that the version/tag/release are unused. Preserve the historical `xml_version` branch and local clinical settings.
2. Update the manifest, regenerate `uv.lock`, and prepend a dated, user-facing changelog entry. Retain prior entries and their reasons; update moved links only.
3. Run synthetic tests, relevant quality checks and build/install verification. Review links, examples and final staged content. Exclude patient data, generated patient outputs, local mappings and credentials.
4. Commit using the configured identity/signing. Push without force only after checking the live remote base; read back the exact branch SHA.
5. Create an annotated `vX.Y.Z` tag at that verified commit (respect configured tag signing), push it and compare the peeled remote tag SHA.
6. Publish a stable GitHub Release from the matching changelog section; do not generate notes from unrelated history or move an existing tag. Read back the tag, release flags/body and Latest state.
7. Download the actual hosted source archive; compare its complete file set and bytes to the release commit, check version/lock and internal links, and run tests/synthetic smoke from the extracted archive.

If a later release needs correction, publish a new patch; never silently repoint a released tag. Keep the primary checkout's unrelated configuration edits unstaged and report them explicitly.

### Where the old pages went

| Former guides | Current home |
|---|---|
| Documentation index | [Root README](../README.md#follow-the-data-not-a-pile-of-guides) |
| CSV inventory, extraction, derived parameters, plotting | [Preprocessing](preprocessing.md) |
| Model inputs, AKI protocol | [Inputs & outcomes](inputs-and-outcomes.md) |
| Classification, model configuration, model plots | [Modeling](modeling.md) and [Rosenblatt diagnostics](rosenblatt-perceptron.md#training-diagnostics) |
| XML pipeline, code structure, release process | This guide |

**Back to:** [project overview](../README.md)
