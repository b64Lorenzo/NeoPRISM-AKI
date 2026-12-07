# NeoPRISM-AKI

[![Latest release](https://img.shields.io/github/v/release/b64Lorenzo/NeoPRISM-AKI)](https://github.com/b64Lorenzo/NeoPRISM-AKI/releases/latest)

Research-only perioperative preprocessing and classification: phase-aware extraction, missingness views, reviewed AKI labels and patient-disjoint model baselines. **Not clinical decision support.** Synthetic tests establish software behaviour, not clinical validity.

```mermaid
flowchart LR
  R[Approved CSVs] --> E[Extract phases and operation index]
  C[Explicit INI mappings] --> E
  E --> V[Dashboards / missingness]
  E --> F[Prediction-time features]
  A[Reviewed outcome evidence] --> X[Patient matrix]
  F --> X
  X --> T[Patient split / train-only transforms]
  T --> M[Train / validate / save]
  M --> P[Artifact-only inference]
```

## Quick start

Use Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/), from the checkout root:

```bash
uv sync --group dev
uv run python -m src.cli --help
uv run python -m pytest -q tests src/models/rosenblatt_perceptron/tests src/tests
```

1. Review [filename identity and private inventories](docs/csv-inventory-and-logging.md).
2. Copy the example INIs; preserve local configurations. Set explicit source fields, units and [phase boundaries](docs/parameter-extraction.md). Merge additions without duplicate sections.
3. Extract approved inputs, then [build model inputs](docs/model-inputs-and-labels.md). Choose prediction-time features and reviewed outcome semantics; see [targets, evidence and clinical limits](docs/aki-labeling-protocol.md).
4. [Train and predict](docs/classification-models.md); use each command's `--help` for options. [XML](docs/xml-pipeline.md) optionally coordinates the same stages. Never run an active clinical configuration as a smoke test.

## Interpretation and safeguards

- Creatinine-derived stage `0` requires an eligible postoperative sample, a valid selected reference, no observed trigger, adequate negative evidence, maximum ascertainment and reliable follow-up through the effective renal cutoff. An inferred next-operation start ends observation but does not itself establish complete negative follow-up. A qualifying `0.3 mg/dL` rise or absolute stage-`3` threshold can establish AKI without a ratio baseline. The software checks supplied timing and units, not whether clinical coverage is complete.
- Recorded `B_i`/`D_i`/`G_i` use `0/1/unknown`; signed model labels map known bits to `-1/+1`, with `aki_stage` separate. `D_i` needs verified vital evidence and an explicit mortality horizon (no default). `G_i=0` if either adverse bit is `1`; `G_i=1` only if both are `0`. The cited NIDDK report does not validate this project's optional 72-hour protocol.
- Models support `aki_label`, `mortality_label`, `favourable_label` and `aki_stage`. Choose only prediction-time-available predictors. Guards reject recognized outcome/assessment names and `postoperative/` columns, but are name-based; custom aliases or arbitrary outcome/follow-up metadata may pass. Timestamps alone do not establish result availability.
- MLP, logistic and hard multi-output training use **real local Ray tasks**; saved-artifact inference does not import/start Ray. [Rosenblatt](docs/rosenblatt-perceptron.md) preserves the pinned course algorithm.
- Perceptron scores are not probabilities. Softmax probabilities are not calibrated clinical risks. External validation, protocol review and repeated-patient study design remain necessary.
- CSVs, dashboards, split IDs, console captures and Ray temporary data are sensitive. Aggregate summaries include exact small counts and are not de-identification.

[Documentation index](docs/README.md) · [Code map](docs/code-structure.md) · [Release guide](docs/release-process.md) · [Attribution](THIRD_PARTY_NOTICES.md)
