# 4 · Rosenblatt course baseline

[Overview](../README.md) → [Modeling](modeling.md) → **Understand the baseline** → [Maintenance](maintenance.md)

The numerical core mirrors `A1assignment/perceptron_rosenblatt.py` in the [pinned NNCI course commit](https://github.com/b64Lorenzo/nnci-course-python/blob/be038b430b599df713ee9de01ef54290306d1671/A1assignment/perceptron_rosenblatt.py). The NeoPRISM adapter adds patient splitting, transforms, persistence and reports; those are not course-reference behaviour.

## Exact update rule

For transformed vector $x\in\mathbb{R}^{N}$ and label $y\in\{-1,+1\}$, initialize $w=0$. In **fixed sample order**, compute signed margin $m=y(w\cdot x)$ and update only when $m\le\theta$:

$$w \leftarrow w + \frac{y}{N}x$$

Convergence is checked at epoch end: **every signed margin must be strictly positive**, regardless of threshold.

```mermaid
flowchart TD
  INIT["Zero weights; fixed example order"] --> M["Compute signed margin"]
  M --> TEST{"margin ≤ threshold?"}
  TEST -->|yes| UPDATE["Add y x / effective dimension"]
  TEST -->|no| NEXT["Next example"]
  UPDATE --> NEXT
  NEXT --> EPOCH{"Epoch complete?"}
  EPOCH -->|no| M
  EPOCH -->|yes| C{"All margins > 0?"}
  C -->|yes| DONE["Converged"]
  C -->|no; budget remains| M
  C -->|budget exhausted| STOP["Not converged; separability unknown"]
```

| Detail | Why it matters |
|---|---|
| Homogeneous by default | No bias input |
| `clamped=True` / `--clamped` | Append constant `+1`; effective dimension and denominator become `N+1`; artifact separates the last coordinate as bias |
| Effective dimension | Includes one-hot and missingness coordinates, not just raw fields |
| No custom learning rate | Fixed `1/N` or `1/(N+1)` |
| Prediction tie | Score `≥0` gives `+1`, although zero training margin fails convergence |
| Negative thresholds allowed | Update violations and convergence violations can differ |
| Strengths | Per-training-pattern update counts, **not feature importance** |
| Epoch budget exhausted | Does not prove nonseparability |

## A graph from the real kernel

![Synthetic Rosenblatt example with the learned decision boundary and the kernel's epoch diagnostics](figures/rosenblatt-synthetic.svg)

The figure is generated from explicitly synthetic two-dimensional points using [`core.train`](../src/models/rosenblatt_perceptron/core.py). It shows training geometry and in-sample diagnostics only — **not patient data, held-out performance or clinical accuracy**. Reproduce it from the checkout:

```bash
uv run python docs/figures/generate_rosenblatt.py
```

The generator contains the points and settings, asserts positive training margins, and writes the SVG. It uses no random cohort or external data.

## Direct kernel

```python
from src.models.rosenblatt_perceptron.core import train_rosenblatt

weights, epochs, updates, converged, strengths = train_rosenblatt(
    [([1.0, 0.0], 1), ([0.0, 1.0], -1)],
    max_epochs=100, threshold=0.0, clamped=False,
)
```

`train_rosenblatt` returns those five values. `train(X, y, *, epochs, threshold, clamped)` returns a model and statistics/history. Neither numerical API splits, preprocesses or shuffles data.

## Patient workflow and stage extension

```bash
uv run python -m src.cli rosenblatt-train --input path/to/patients_labeled.csv --output path/to/rosenblatt --train-fraction 0.8 --seed 2026 --max-epochs 100
uv run python -m src.cli rosenblatt-predict --model path/to/rosenblatt/model.json --input path/to/patients_unlabeled.csv --output path/to/predictions.csv
```

Seed controls patient split/resulting order, **not epoch shuffling**. New training is homogeneous by default. Existing schema-version-1 weights/bias remain inferable; targetless legacy binary artifacts mean AKI.

**Migration:** the direct `train()` API no longer accepts `learning_rate`, `shuffle` or `seed`; use its course-constrained signature above and keep the split seed in the patient workflow. Loading old weights does not turn earlier training runs or metrics into course-parity evidence.

All three signed binary targets are supported. For **either** `aki_stage` or `aki_observed_stage`, four one-vs-rest fits use class order `[0,1,2,3]`; largest raw score wins, ties prefer the earlier class. `aki_observed_stage` is provisional observed severity, **not** a clinically ascertained maximum. Select it with `--target-column aki_observed_stage` only after building a matrix under the explicit [assessment policy](inputs-and-outcomes.md#provisional-versus-strict-assessment).

The saved multiclass artifact and Rosenblatt prediction loader retain the exact target and its semantics. Frozen inference does not refit or use Ray. This adapter does not alter the course update equations or infer clinical evidence. See [shared split/transform safeguards](modeling.md#split-and-transformation-contract).

The stratified patient split still requires at least two observed classes and two patients in **each observed class**. A singleton severe class fails rather than being dropped. With an absent class, a fit can have partial target coverage while still emitting the fixed four score columns. All-negative heads are fitted for absent classes, and the argmax can **predict a class absent from training**; that is not evidence that class can be recognized. Saved loading requires the full ordered four-class vocabulary. Inspect `class_support`, `target_class_coverage`, missing classes and undefined ROC curves before interpreting results. Four output scores do **not** establish complete four-class evaluation.

## Training diagnostics

Binary training writes `plots/convergence/epoch_history.csv`; stage fitting writes a directory per one-vs-rest stage. Matplotlib plots include updates, threshold violations, accuracy, loss and margin.

| Field | Definition |
|---|---|
| `violations` | Signed margin ≤ configured update threshold |
| `nonpositive_margins` | Signed margin ≤ 0; convergence requires zero |
| `training_accuracy` | Strict positive-margin fraction; zero ties do not count |
| `perceptron_loss` | Mean `max(0, -y·score)` on training rows |
| `strengths` | Per-pattern update counts |

A positive threshold can leave threshold violations after convergence. Training history is in-sample, not generalization evidence; held-out prediction uses score zero → `+1`. [Held-out reports and ROC interpretation](modeling.md#artifacts-and-evaluation) are shared with the other baselines.

**Next:** [automate, extend and release →](maintenance.md)
