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

| Artifact | Meaning / privacy |
|---|---|
| `model.json` | Versioned parameters, target semantics, frozen transform; no patient IDs |
| `split.json`, validation/novel predictions | **Sensitive** patient identifiers |
| `history.csv`, `training.html` | In-sample loss/accuracy, not validation curves; [Rosenblatt histories](model-plots.md) differ |
| `validation/metrics.json`, `confusion_matrix.csv/.html/.png` | Rows true, columns predicted; binary `[-1,+1]`, stage `[0,1,2,3]`, absent classes included; small-cell reports are suppressed |
| `validation/roc_curve.html` | Continuous held-out scores; target-specific positive class, or stage one-vs-rest macro AUROC; suppressed with unsafe confusion counts |
| `cohort_summary.json` | Original matrix grouped by model targets **before** evidence filtering/splitting; aggregate only |

Five-count suppression also applies to classifier outputs. Training, validation, evidence-exclusion and unlabeled-exclusion totals are withheld together from the returned training stats and `model.json` when any linked count is below five; `split.json` exclusion totals follow the same rule. If any validation confusion-matrix cell is below five, all matrix cells, per-class supports and dependent metrics are withheld from the returned result and `metrics.json`; CSV cells read `SUPPRESSED`, and HTML/PNG reports are replaced with count-free notices. ROC counts and curves are also suppressed in that case. `privacy_suppressed: true` distinguishes privacy suppression from undefined metrics; `null` is not zero. ROC otherwise uses scores, not hard predictions. Undefined stage AUROCs are listed/excluded from macro AUROC. Other macro metrics average defined class values; balanced accuracy averages recall. PNGs need matplotlib. `src.models.evaluation.save_classification_report` is reusable; partial score matrices require exact `score_labels` mapping, except one-dimensional binary positive scores.

Validation plot writers independently fail closed on missing, malformed or small confusion-matrix cells, including when called with raw metrics. Generating reports for a different target removes stale ROC, precision-recall and classification-metric PNGs from the validation plot directory.

Cohort summaries infer no clinical units: features with finite numeric observed values are numeric, otherwise categorical. Quartiles interpolate. Target groups with fewer than five rows are omitted; exact target totals, group sizes, and all feature observation/missingness counts and percentages are withheld. Numeric statistics require at least five observed values. Categorical categories appear only when every cell has at least five observations and the field has no more than twenty categories; category counts and percentages remain withheld, otherwise the whole categorical summary is suppressed. Identifier-like features are omitted. **Aggregate-only output is not formal de-identification**; review before sharing.

Perceptron scores are not probabilities; softmax probabilities are not calibrated clinical risks. Inference is not clinical truth. Synthetic tests imply no patient performance; external validation, calibration, uncertainty and drift assessment remain necessary.
