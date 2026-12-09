# 3 · Modeling

[Overview](../README.md) → [Inputs & outcomes](inputs-and-outcomes.md) → **Fit & evaluate** → [Rosenblatt](rosenblatt-perceptron.md) / [Maintenance](maintenance.md)

Start with a reviewed matrix, explicit target and prediction-time feature list. For a creatinine-based study requiring both phases, enable the [paired-creatinine cohort requirement](inputs-and-outcomes.md#optional-paired-creatinine-training-cohort) in the input builder and rebuild before training. The filter applies before splitting; it is not a classifier flag. These baselines provide software experiments, not validated clinical risk estimates.

## Choose a learner and target

| CLI prefix | Learner | Output / training execution |
|---|---|---|
| `rosenblatt` | [Pinned course binary perceptron](rosenblatt-perceptron.md); four one-vs-rest fits for stage | Uncalibrated raw scores; no Ray |
| `multioutput` | Hard multiclass linear mistake learner, **not** a softmax network | `score_<class>`; one real local Ray task |
| `logistic` | Regularized full K-class softmax, including K=2 | Class probabilities; one real local Ray task |
| `mlp` | Configurable hidden widths/activations; softmax classification | Class probabilities; one real local Ray task |

All four support `aki_label`, `mortality_label`, `favourable_label` (`-1/+1`), `aki_stage` and `aki_observed_stage` (`0..3`). Default target: `aki_label`. `+1` is adverse for AKI/mortality but **favourable** for `favourable_label`. The three shared classifiers learn only observed training classes; Rosenblatt stage fitting uses the fixed four-class one-vs-rest order. Saved class order controls output columns.

`aki_observed_stage` means **provisional observed severity**, not a clinically ascertained maximum. `aki_stage` retains strict/external maximum-stage semantics, including the existing automatic stage-3 ceiling exception. Choose the [input assessment policy](inputs-and-outcomes.md#provisional-versus-strict-assessment) before training; selecting a model target does not derive/review labels. Never switch semantics by relabeling an old artifact.

## Train, then predict from the artifact

These are command templates, not a request to process local clinical files:

```bash
uv run python -m src.cli mlp-train --config config/models.example.ini --input path/to/matrix.csv --output path/to/model --target-column aki_label --features preoperative/age preoperative/bmi
uv run python -m src.cli mlp-predict --model path/to/model/model.json --input path/to/unlabeled.csv --output path/to/predictions.csv
```

Use the corresponding `logistic-`, `multioutput-` or `rosenblatt-` commands for another family. Omit the model INI for Rosenblatt; it has its own course-constrained settings. Use `--target-column aki_observed_stage` for a regenerated provisional ordinal matrix, or `--target-column aki_stage` for the distinct maximum-stage target.

```mermaid
sequenceDiagram
  participant D as Driver
  participant R as Local Ray worker
  participant I as Artifact inference
  D->>D: Apply evidence filter, exclude unknown selected target
  D->>D: Stratified patient-disjoint split
  D->>D: Fit transform on training rows only
  D->>R: Arrays + settings (non-Rosenblatt)
  R-->>D: Fitted model + worker provenance
  D->>D: Save artifact, evaluate held-out patients
  D->>I: Artifact + new matrix
  I->>I: Frozen transform, predict without Ray
```

### Split and transformation contract

- Matrix headers and nonempty patient IDs must be unique. Do not concatenate repeated operation rows into a matrix as if they were independent people.
- Evidence filtering happens before splitting. Unknowns are excluded for the **selected target**, not globally across targets.
- A stratified holdout requires at least two observed classes and at least two patients in each observed class. Seed controls split/order, not clinical representativeness.
- A present class with only one patient is an error, not permission to drop/merge it or use an unstratified split; the diagnostic includes actual `class_counts`. An absent ordinal class can leave partial target coverage when the remaining observed classes satisfy the guard. This is **not complete four-class evaluation**.
- Numeric training values determine median imputation, mean and population standard deviation (`scale=1` if zero). A missing indicator is appended.
- Categorical features use sorted training vocabularies and a missing indicator. Unseen categories activate no known category. A fully missing training feature fails.
- Transforms are frozen in the artifact; inference does not refit them. Leakage guards block reserved outcome/audit names by exact name or final path component (for example, `unphased/recorded_deceased`) and reject `postoperative/` predictors. Arbitrary aliases and result-time availability still need human review.

## Configuration ownership and precedence

| Interface | Owns |
|---|---|
| CLI / XML | Matrix/output paths, target, ordered features, split fraction and seed |
| Model INI | Architecture, initialization, training and local Ray resources |
| Artifact | Target semantics, model weights, class order and frozen transform |

[`models.example.ini`](../config/models.example.ini) is the commented settings reference. With `--config`, **any explicit architecture/training override fails**, even if equal to the INI. Without INI, flags/defaults remain available and the three non-Rosenblatt families still use Ray. `--profile NAME` requires config; default section is the selected model type. Profiles require matching `model_type`; every declared profile is validated, with no inheritance. XML may reference `config`/`profile`, but must not mix INI and inline training options.

Model INI parsing is strict: UTF-8/BOM, case-sensitive names, no duplicate/unknown/wrong-model keys, `[DEFAULT]`, interpolation, includes or executable expressions. Put comments on separate lines; inline comments are literal values. Complete finite numeric tokens and nonempty list items are required. The loader, not direct dataclass construction, performs validation; parsing starts no workers and creates no directories.

### Learner settings in brief

| Model | Important constraints |
|---|---|
| MLP / logistic | Positive epochs/rate/batch size; nonnegative tolerance (zero disables loss-improvement stopping); classifier output/loss is softmax/cross-entropy |
| MLP | Per-hidden-layer widths and activations; no L2 key. `hidden_layers=` explicitly means no hidden layers, not the omitted default |
| Logistic | Full K-way softmax even for K=2; finite nonnegative L2 regularizes weights only, not bias |
| Hard multi-output | Positive epochs/rate; linear/mistake-rate behaviour; no hidden/initializer, minibatch, tolerance or L2 keys |

```ini
[compact_mlp]
model_type = multilayer_perceptron
hidden_layers = 16,8
hidden_activations = relu,tanh
init_methods = he,xavier,xavier
```

`hidden_activations` is one per hidden layer, never broadcast: ReLU, leaky ReLU, sigmoid, tanh or linear. Omission selects ReLU. `init_methods`, if supplied, covers hidden **and output** layers: He, Xavier or zero. Without hidden layers, one output initializer is still required. Omission chooses He for ReLU/leaky ReLU and Xavier otherwise. Zero may preserve hidden symmetry. Low-level numerical APIs expose modes outside this classifier INI contract.

### Numerical interpretation

- **Logistic:** `z = XWᵀ + b`, `p = softmax(z)`; objective is mean negative log likelihood plus `(λ/2)‖W‖²`. Stable log-softmax and actual minibatch sizes, including the remainder, are used.
- **MLP:** configurable hidden layers followed by a softmax classifier trained with cross-entropy.
- **Hard multi-output:** after a mistake, add `rate*x` to the true class row and subtract it from the predicted row, with analogous bias updates. Stop after an epoch without mistakes. Loss is mistake rate, not cross-entropy.
- **Rosenblatt:** fixed-order, dimension-scaled updates and strict positive-margin convergence; [full definition and graph](rosenblatt-perceptron.md).

### Local Ray and path rules

One actual worker task executes each supported fit: no remote/GPU backend, data-parallel training, retry or silent in-process fallback. `num_cpus`/`cpus_per_task` are scheduling reservations, not hard thread limits or data partitions. An existing Ray context is refused; owned contexts shut down after success/failure, and timed-out tasks are cancelled.

| `[ray]` key | Default / validation |
|---|---|
| `num_cpus` | `1`; positive integer |
| `cpus_per_task` | `1.0`; positive finite, no greater than `num_cpus` |
| `timeout_seconds` | `300.0`; positive finite task wait |
| `temp_directory` | Empty: `neoprism-ray` under Python temp; otherwise explicitly resolved |

CLI config paths are cwd-relative; XML model config paths are XML-relative. Relative `temp_directory` is **model-INI-directory-relative**, with no environment/tilde expansion. Ray support on Windows is beta: choose a short approved scratch path; the adapter rejects paths that would exceed native limits. Use separate scratch dirs for concurrent jobs. Telemetry defaults off unless `RAY_USAGE_STATS_ENABLED` is set.

Workers receive arrays/settings, not source paths or patient IDs, but arrays, object-store files and logs remain sensitive. Saved-artifact inference does not import/start Ray or require the training INI.

## Artifacts and evaluation

| Artifact | Meaning / handling |
|---|---|
| `model.json` | Versioned parameters, target semantics, frozen transform; does not serialize the `patient_id` column, but fitted categorical vocabularies can retain sensitive literals |
| `split.json` | Patient IDs by split; sensitive |
| `history.csv`, `training.html` | Shared-classifier in-sample history, not validation curves |
| `validation/metrics.json` | Held-out exact metrics and target semantics |
| `validation/confusion_matrix.csv/.html/.png` | Exact counts; rows truth, columns prediction |
| `validation/roc_curve.html` | Continuous-score ROC; undefined where classes are insufficient |
| `cohort_summary.json` | Exact aggregates before evidence filtering/splitting; not de-identification |
| Prediction CSV | Patient IDs and outputs; sensitive |

HTML reports are self-contained; Matplotlib adds PNGs. Binary precision-recall plots require both classes. ROC uses continuous scores, **not hard predictions**. Stage macro AUROC averages defined one-vs-rest curves only and identifies undefined classes; `null` means undefined, not zero. Rosenblatt has [additional convergence diagnostics](rosenblatt-perceptron.md#training-diagnostics).

For ordinal experiments, inspect `model.json` → `training` and `split.json`: `class_support` counts every declared class in `all_labeled`, `training` and `validation`; `target_class_coverage` is `complete` or `partial`, and `missing_target_classes` lists absent classes. Complete coverage means classes were present, not that sample sizes are adequate. Review per-class support and undefined ROC classes before quoting a macro score. Rare severe classes are never silently dropped or merged.

Artifacts and validation metrics preserve the exact `target_column` and `target_semantics`. Where matrix assessment metadata exists, `model.json` also carries assessment/provenance under `research_metadata`; it does not adjudicate or repair the input. Saved inference preserves the observed-stage target, class order and frozen transform, including Rosenblatt's multiclass loader. Do not mix predictions from `aki_observed_stage` and `aki_stage` as if they were the same endpoint.

Collected assessment metadata, like `cohort_summary.json`, describes the original matrix **before** evidence filtering and the target-specific split. It is not proof that every retained policy/provenance value applies to the final fitted cohort. Rosenblatt's fixed four-head extension can predict a class absent from training; the three other learners use their observed training-class subset.

Small cells are not suppressed. Perceptron scores are not probabilities; softmax probabilities are not calibrated clinical risks. One split establishes neither generalization nor calibration, clinical utility or external validity.

**Next:** [inspect the course algorithm →](rosenblatt-perceptron.md) or [automate the verified workflow →](maintenance.md)
