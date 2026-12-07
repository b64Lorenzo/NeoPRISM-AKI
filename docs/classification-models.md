# Classification baselines

## Choose a model

| Model / CLI prefix | Learner | Outputs |
|---|---|---|
| `rosenblatt` | [Pinned binary course update](rosenblatt-perceptron.md); four one-vs-rest fits for stage | Uncalibrated decision scores |
| `multioutput` | Hard multiclass linear mistake learner, **not** a softmax network | `score_<class>` |
| `logistic` | Regularized multinomial softmax, including two-class problems | Class probabilities |
| `mlp` | Configurable hidden widths/per-layer activations | Class probabilities |

All models support `--target-column aki_label` (default), `mortality_label`, `favourable_label`, or `aki_stage`: the first three are signed binary (`-1/+1`), stage is ordinal (`0`–`3`). Target meanings differ: `+1` is adverse for AKI/mortality, favourable for `favourable_label`. Only observed classes can be learned; score/probability columns follow saved class order. See [outcome semantics](aki-labeling-protocol.md).

## Train and predict

Set architecture/training/local Ray resources in [model INIs](model-configuration.md); use `--help` for CLI options. Do not mix `--config` with architecture/training flags. Data paths, target, ordered features, split fraction and seed remain CLI/XML settings.

```bash
uv run python -m src.cli mlp-train --config config/models.example.ini --input path/to/matrix.csv --output path/to/mlp
uv run python -m src.cli mlp-predict --model path/to/mlp/model.json --input path/to/unlabeled.csv --output path/to/predictions.csv
```

Replace `mlp` with `logistic` or `multioutput` for those command pairs; Rosenblatt has its own guide. Flag-only training remains supported and still uses real Ray for these three families.

```mermaid
sequenceDiagram
  participant D as Driver
  participant R as Local Ray worker
  participant A as Artifact inference
  D->>D: Select known target / patient-disjoint split
  D->>D: Fit transforms on training patients only
  D->>R: Numeric arrays and model settings
  R-->>D: Fitted parameters / training history
  D->>D: Held-out reports / saved model
  D->>A: JSON with frozen transform
  A->>A: Predict without Ray or refitting
```

At least two observed classes with two patients each are needed for stratified holdout. Unknowns are excluded by the **selected target**, not globally. Numeric median imputation/standardisation, categorical vocabulary and missing indicators are fitted on training patients only. Unseen categories activate no known category; a fully missing training predictor fails. Built-in guards reject patient IDs, raw outcome bits, target/assessment metadata, and any `postoperative/` feature—even explicitly selected. The guard is name-based; custom aliases or arbitrary outcome/follow-up metadata may pass. Select only prediction-time-available predictors. A single split does not solve dependence from pooled repeated episodes.

## Numerical scope

- Logistic: `Z = X @ W.T + b`; stable per-sample softmax; objective `mean(-log p(y|x)) + (l2/2)*sum(W**2)`. Biases unregularized; gradients average the actual batch, including remainder.
- MLP: ReLU/leaky ReLU/sigmoid/tanh/linear hidden activations, He/Xavier/zero initialization. CLI/INI classification uses softmax/cross-entropy from logits. Pure numerical APIs additionally permit sigmoid/BCE or regression (`0.5 * mean(squared error)` over samples **and outputs**); gradients precede updates.
- Hard multi-output: zero initial rows/biases; seeded permutation each epoch; on mistakes add `rate*x`/`rate` to true row/bias and subtract from predicted row/bias. Argmax ties choose first saved sorted class; stop after an epoch with zero online mistakes. Loss is mistake rate, not cross-entropy.

Kernels in `src.models.logistic_regression` and `src.models.neural_network` expose `fit`, `predict`, `to_dict`/`from_dict` without patient I/O, implicit splits or Ray. The patient workflow is `src.models.classification.fit(...)`.

## Artifacts and interpretation

| Artifact | Contents / handling |
|---|---|
| `model.json` | Versioned parameters, target semantics, and frozen transform; no patient IDs |
| `split.json`, validation/novel predictions | Contain patient identifiers; store and share with appropriate access controls |
| `history.csv`, `training.html` | In-sample loss/accuracy, not validation curves; [Rosenblatt histories](model-plots.md) differ |
| `validation/metrics.json`, `confusion_matrix.csv/.html/.png` | Exact held-out counts and metrics; rows true, columns predicted; binary `[-1,+1]`, stage `[0,1,2,3]`, absent classes included |
| `validation/roc_curve.html` | Continuous held-out scores; target-specific positive class, or stage one-vs-rest macro AUROC |
| `cohort_summary.json` | Exact aggregate counts/statistics over the original matrix before evidence filtering/splitting; identifier-like features and patient IDs are excluded |

No small-cell or high-cardinality suppression is applied to classification metrics or cohort summaries. Counts reflect the actual supplied cohort and validation split; interpret them in context and handle artifacts containing patient identifiers as sensitive. ROC/AUROC may be undefined when the held-out labels do not contain the classes required for the calculation. `null` in metrics means undefined, not zero. ROC otherwise uses scores, not hard predictions. Undefined stage AUROCs are listed/excluded from macro AUROC. Other macro metrics average defined class values; balanced accuracy averages recall. PNGs need matplotlib. `src.models.evaluation.save_classification_report` is reusable; partial score matrices require exact `score_labels` mapping, except one-dimensional binary positive scores.

Validation plot writers report the exact confusion matrix, including small cells. Generating reports for a different target removes stale ROC, precision-recall and classification-metric PNGs from the validation plot directory.

Cohort summaries infer no clinical units: features with finite numeric observed values are numeric, otherwise categorical. Quartiles interpolate. Exact target totals, group sizes, feature observation/missingness counts and percentages, and all observed categorical values are included, even for small groups. Identifier-like features are omitted, and the summary never emits patient-level records or IDs. Aggregate-only output is not formal de-identification; review before sharing.

Perceptron scores are not probabilities; softmax probabilities are not calibrated clinical risks. Inference is not clinical truth. Synthetic tests imply no patient performance; external validation, calibration, uncertainty and drift assessment remain necessary.
