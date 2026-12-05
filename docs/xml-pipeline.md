# XML pipeline

Optional orchestration over existing INI-backed stages; not a new clinical catalog. Copy [the disabled example](../config/pipeline.example.xml), review every referenced INI/path, then enable only intended `run` flags. **Active local `config/pipeline.xml` may differ; never assume it is disabled or use it as a test fixture.**

```bash
uv run python -m src.cli pipeline --config path/to/reviewed-pipeline.xml
```

```mermaid
flowchart LR
  V[Validate XML / enabled model INIs] --> H[CSV inventory]
  H --> E[Extraction]
  E --> P[Plotting]
  P --> I[Input builder]
  I --> M[Models in XML order]
```

Each stage is optional. Paths are explicit: no stage inherits another's inputs/outputs. Set model `inputMatrix` even when preprocessing will create it. `inputsModel unlabeled="true"` corresponds to `--unlabeled`; training still requires its selected target.

## Structure and paths

Root: unnamespaced `pipelineConfiguration`, optional singleton `preprocessing` then `models`; no `general` wrapper. Empty/preprocessing-only/model-only documents are supported. Booleans: `true|false|1|0`; omitted `run` is false.

Within `preprocessing`, declare optional singleton elements **in order**:

| Element | Required | Optional |
|---|---|---|
| `csvHeader` | `outputDir`; ≥1 `input` text child | `run`, `grouping` (only `ref`, default `ref`); literal `field` children |
| `extraction` | `config`, `outputDir`; ≥1 `input` | `run` |
| `plotting` | `config` | `run` |
| `inputsModel` | `config` | `run`, `unlabeled` |

`csvHeader` reads rows only for explicit field selections; [inventory privacy/identity](csv-inventory-and-logging.md) applies. `field` whitespace is literal. Other surrounding column/path whitespace is trimmed.

Each `model` requires unique `id`, registered `type`; optional `run`, `evidenceFilter="all"`. Children **in order**:

1. `inputMatrix`, `outputDir`, `targetColumn` text.
2. `features` with one or more distinct ordered `column` children.
3. `split` with finite `0 < trainFraction < 1` and nonnegative decimal integer `seed`.
4. `options` containing empty `option` elements with `name`, `value` (empty container selects defaults).

IDs: `[A-Za-z_][A-Za-z0-9_.-]*`; types/options: `[a-z][a-z0-9_]*`. Column case/internal whitespace is preserved. Built-ins support signed binary `aki_label`, `mortality_label`, `favourable_label` and ordinal `aki_stage`. Feature guards reject recognized outcomes/assessment metadata and `postoperative/` columns, including explicitly selected fields. The guard is name-based; an unrecognized alias can pass. See [target and filter semantics](model-inputs-and-labels.md).

**All XML-written paths are relative to the XML directory**, absolute paths unchanged; no cwd change, environment or tilde expansion. Referenced INIs retain their own resolution rules. Model INI `temp_directory` is INI-relative. Moving XML requires reviewing paths.

## Built-in model options

For `multilayer_perceptron`, `multi_output_perceptron`, `logistic_regression`, prefer:

```xml
<options>
  <option name="config" value="models.example.ini"/>
  <option name="profile" value="multilayer_perceptron"/>
</options>
```

Profile defaults to model type and must match its declared `model_type`. INI is authoritative: mixing a reference with any inline training/architecture option fails even if equal. Enabled INIs preflight before preprocessing; disabled references are unopened. [Model configuration](model-configuration.md) owns settings, not this guide.

Legacy inline options use Python keyword names, not CLI spellings. Inspect `src/pipeline/registry.py` for each strict accepted set. Rosenblatt accepts `epochs`, `threshold`, `clamped` (no learning-rate override) and uses its binary course kernel for all three signed binary targets; `aki_stage` uses four one-vs-rest fits. Recorded bits `B_i`/`D_i`/`G_i` are not model targets. The other three patient workflows use actual local Ray, including inline-option runs. Artifact prediction needs neither training INI nor Ray.

## Validation and failures

- All XML structure/options validate before execution, including disabled entries. Unknown types/attributes/elements, duplicate/missing singleton nodes, mixed text and bad order fail. Disabled references are not opened.
- Enabled model output directories must be distinct after resolution; outputs hidden inside preprocessing INIs are not cross-checked. Matrix existence is checked immediately before a model, after preprocessing.
- Sequential, **not transactional or sandboxed**: failures stop later work, completed stages remain. Nonzero handler status propagates; backend overwrite policies apply. Startup logging precedes config loading.
- Runtime uses stdlib ElementTree, at most `MAX_XML_BYTES + 1` bytes (default ceiling 1 MiB); rejects oversized input, DTDs (including UTF-16), processing instructions; comments allowed. No external schema fetch/XInclude. Malformed XML becomes `ValueError`.
- [The XSD](../config/pipeline.xsd) is an optional editor/validation aid, not runtime dependency. Plugin registration, target/options compatibility, finiteness and resolved-output conflicts remain runtime checks; `xsi:noNamespaceSchemaLocation` is only a hint.

Test only synthetic configurations; never enable active clinical XML for verification.

## Extension API

| Symbol | Contract |
|---|---|
| `src.pipeline.run.run_pipeline(config_path, registry=None)` | Execute validated stages; success status zero; does not persist backend result dictionaries |
| `src.pipeline.config.load_config(config_path, registry=None, *, max_bytes=MAX_XML_BYTES)` | Immutable `PipelineConfig`: preprocessing and ordered prepared model steps; common settings at step `.config` |
| `ModelRegistry.register(model_type, parse_options, handler)` | Bind parser `(ModelConfig, Mapping[str,str]) -> T` and handler `(ModelConfig,T) -> int\|None` |
| `ModelConfig` | Immutable ID/type, matrix/output/target/features/split/seed, `evidence_filter`, `run`, XML `source_dir` |

Use `create_default_registry()` to extend built-ins or `ModelRegistry()` for custom-only. Duplicate/noncallable registrations fail. The same supplied registry parses and executes; each step captures its typed options/handler. Parsers must reject unknown options, return immutable settings and avoid training/output side effects; disabled entries must not open references. Backend imports, clinical reads and output creation belong only in enabled handlers. No loader switch/XSD type enum is needed for a new registered model.
