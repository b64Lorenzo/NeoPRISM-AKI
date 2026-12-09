# NeoPRISM-AKI

[![Latest release](https://img.shields.io/github/v/release/b64Lorenzo/NeoPRISM-AKI)](https://github.com/b64Lorenzo/NeoPRISM-AKI/releases/latest)
[![Python 3.12–3.13](https://img.shields.io/badge/python-3.12%E2%80%933.13-63d8d2)](pyproject.toml)

**From perioperative exports to reproducible research baselines.** NeoPRISM-AKI extracts phase-aware observations, makes missingness visible, builds explicitly defined outcome targets, and fits patient-disjoint classifiers.

![NeoPRISM-AKI workflow: inspect approved exports, extract and review, build a matrix with separate outcome evidence, train and evaluate, then predict from a frozen artifact](docs/figures/workflow.svg)

> **Research only — not clinical decision support.** Synthetic tests verify software behaviour, not clinical validity. Missing evidence is not a negative outcome; model scores and probabilities are not validated clinical risks.

## Start here

From the checkout root, with **Python 3.12 or 3.13** and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --group dev
uv run python -m src.cli --help
uv run python -m pytest -q tests src/models/rosenblatt_perceptron/tests src/tests
```

This setup/help/test path needs no clinical dataset. Use the source checkout for the examples and configuration templates; the wheel contains the runtime, not those files.

### Follow the data, not a pile of guides

| Step | Guide | What you will decide |
|---|---|---|
| **1 · Inspect & extract** | [Preprocessing](docs/preprocessing.md) | Filename identity, source mappings, operation phases, derived values and dashboards |
| **2 · Define the study** | [Inputs & outcomes](docs/inputs-and-outcomes.md) | Prediction time, feature aggregation, AKI/mortality evidence and repeated operations |
| **3 · Fit & evaluate** | [Modeling](docs/modeling.md) | Learner, INI profile, target, patient split, artifacts and interpretation |
| **4 · Understand the baseline** | [Rosenblatt](docs/rosenblatt-perceptron.md) | Exact course algorithm, a synthetic decision-boundary graph and diagnostics |
| **5 · Automate & maintain** | [Maintenance](docs/maintenance.md) | XML orchestration, code map, extensions, verification and releases |

**For a first study:** read 1 → 2 → 3. **For the course algorithm:** go straight to 4. **For maintainers:** start at 5.

### First real workflow

1. Review the [filename grammar](docs/preprocessing.md#filename-identity) and reconcile filename families with authoritative identities. Never treat a file count as a verified cohort count.
2. Copy the appropriate `*.example.ini` files **only where local INIs do not already exist**. Review source fields, units, boundaries, paths and outcome assumptions. Templates are not clinically verified mappings.
3. Extract approved inputs into a fresh destination. Build a matrix from reviewed extraction views and prediction-time-available features.
4. Train on a selected target; predict later using the saved artifact and an unlabeled matrix. Keep repeated operations from the same person in the same study group.

The guides contain stage-specific commands. The CLI's `--help` is the option reference. [XML](docs/maintenance.md#xml-orchestration) is optional; do not run an active clinical configuration as a smoke test.

### Choose the experiment explicitly

| Goal | Start with | Target / important distinction |
|---|---|---|
| First operation, exploratory severity without manual review evidence | [First-operation workflow](docs/inputs-and-outcomes.md#first-operation-only-study) | `aki_observed_stage` (0–3 when assessable); not clinically ascertained maximum stage |
| First operation, strict ascertainment | Same workflow's strict template | `aki_stage`; genuine reviewed episode evidence and a renal window are required |
| Repeated operations with a chronological reference lookback | [Reference policy](docs/inputs-and-outcomes.md#reference-lookback-is-not-phase-reassignment) | Independent episode matrices; prior-postoperative references require explicit opt-in |

First mode aligns predictors, outcomes and optional paired-creatinine eligibility to operation 1, even if its outcome is unknown. Different modes/policies need separate outputs and can yield different cohorts/splits. These are exploratory research configurations, not validated clinical protocols.

## What is implemented

| Area | Supported behaviour |
|---|---|
| Preprocessing | Explicit INI mappings; timed/untimed observations; multiple-operation views; deterministic BMI/duration derivations; missingness, availability and patient dashboards |
| Outcomes | External AKI labels or configurable creatinine-only derivation; independently recorded renal, mortality and favourable bits; explicit unknowns and evidence provenance |
| Baselines | Course Rosenblatt, hard multiclass multi-output perceptron, multinomial logistic regression and configurable MLP |
| Execution | Standalone CLI stages; optional sequential XML; real local Ray training for the three non-Rosenblatt classifiers; artifact-only inference without Ray |

## Know the limits before interpreting results

- **Outcome definitions matter.** Provisional binary/observed-stage creatinine labels can use incomplete observation; observed stage 0 is not clinically established absence of AKI. Strict negative/maximum-stage assessment needs additional evidence. Only serum-creatinine criteria are automated. [Read the exact contract](docs/inputs-and-outcomes.md#provisional-versus-strict-assessment).
- **Mortality has no default horizon.** `D_i` needs reviewed vital evidence and an explicit window. A source field named `adm_deceased` is not automatically postoperative 30-day mortality. The cited NIDDK report does not validate the project's optional 72-hour renal window.
- **Prediction time is a study decision.** Postoperative/outcome-name guards are name-based, not proof against leakage. Custom aliases and delayed laboratory results require review; operation duration is unavailable before operation end.
- **Evaluation is not validation of clinical use.** Patient splitting precedes fitted transforms. A held-out split does not establish calibration, external validity or clinical utility. Perceptron scores are uncalibrated; softmax probabilities are not calibrated clinical risks.
- **Outputs remain sensitive.** Reports contain exact counts, including small cells. CSVs, dashboards, split IDs, console captures and Ray scratch data require approved handling. Aggregation is not de-identification.

## Project and release notes

v0.9.3 adds an opt-in [paired-creatinine cohort requirement](docs/inputs-and-outcomes.md#optional-paired-creatinine-training-cohort) for labeled training matrices; existing defaults and outcome definitions are unchanged. v0.9.2 consolidated the documentation and added explanatory visuals. Consult the [changelog](CHANGELOG.md) before reusing old outputs.

v0.11.0 adds configurable extraction of a source-recorded deceased flag; it is not a clinical mortality target or evidence of survival when missing. The v0.10.0 release added first-operation selection, explicit reference lookback and independent provisional/strict assessment. [Regenerate earlier experimental matrices/artifacts](docs/inputs-and-outcomes.md#migrating-earlier-experiments) that stored provisional stages as `aki_stage`; they are not clinical maximum-stage datasets.

[Changelog](CHANGELOG.md) · [Release process](docs/maintenance.md#versioning-and-releases) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
