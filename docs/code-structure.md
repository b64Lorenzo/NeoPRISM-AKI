# Code map

```mermaid
flowchart TD
  CLI[src.cli] --> INV[preprocessing.csv_header]
  CLI --> EXT[preprocessing.parameters]
  CLI --> PLOT[preprocessing.plotting]
  CLI --> INPUT[preprocessing.inputsModel]
  CLI --> MODELS[models]
  CLI --> XML[pipeline]
  XML --> INV
  XML --> EXT
  XML --> PLOT
  XML --> INPUT
  XML --> MODELS
  EXT --> META[operation_metadata]
  META --> PLOT
  META --> INPUT
  INPUT --> MODELS
```

| Owner | Responsibility / extension point |
|---|---|
| `src/cli.py` | Subcommands, invocation context and failure handling |
| `src/utils/patient_files.py`, `csv_utils.py` | Ref-only filename families with numeric file parts, and CSV reading |
| `src/utils/logger.py` | Append-only structural run log; [privacy contract](csv-inventory-and-logging.md#logging) |
| `src/preprocessing/csv_header/` | Header inventories, opt-in literal-value reports, staged publication |
| `src/preprocessing/parameters/` | INI catalog, timeline, extraction, derivation registry, digest-backed view ownership |
| `src/preprocessing/operation_metadata.py` | Shared validated operation windows and legacy summary fallback |
| `src/preprocessing/plotting/` | Independent plot selections, extracted observations, patient HTML |
| `src/preprocessing/inputsModel/` | Predictor aggregation, independent AKI/mortality/favourability assessments and operation-keyed matrices; no model fitting |
| `src/models/contracts.py`, `data.py` | Four target contracts and name-based leakage guards, patient splits and frozen transforms |
| `src/models/classification.py`, `factory.py`, `ray_backend.py` | Training orchestration, construction/restoration, real local worker lifecycle |
| `src/models/evaluation/` | Shared cohort summaries, metrics and reports |
| `src/models/{neural_network,logistic_regression,multi_output_perceptron,rosenblatt_perceptron}/` | Numerical learners; Rosenblatt also owns its patient adapter and stage wrapper |
| `src/pipeline/` | Strict XML config, parser/handler registry, sequential execution |

## Configuration ownership

- Parameter INI: source mappings, phases, units and deterministic derivations.
- Input-builder INI: extracted paths, available predictors, outcome strategy and reviewed evidence.
- Plotting INI: display selection and destinations; plotting never re-extracts boundaries.
- Model INI: architecture/training/Ray; CLI/XML: matrix, target, features and split.
- XML: orchestration only. Its paths are XML-relative; referenced INIs retain their own resolution rules.

Numerical kernels do not split patients, read clinical files or start Ray. The shared driver sends numeric arrays/settings—not patient IDs—to one local worker task per fit. Inference restores JSON without Ray. See [derivation extensions](derived-parameters.md#extend-the-registry) and [model registry extensions](xml-pipeline.md#extension-api).

Tests use generated synthetic records and verify absent as well as present boundaries. No production configuration or results are test fixtures.

`uv build` produces wheel/sdist preserving `src.*`; installed entry point is `python -m src.cli`. Wheels omit example configs, tests and clinical data: supply explicit configuration/data paths outside a checkout.
