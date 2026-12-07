# Rosenblatt course baseline

## Exact reference algorithm

The numerical core follows `A1assignment/perceptron_rosenblatt.py` in [b64Lorenzo/nnci-course-python](https://github.com/b64Lorenzo/nnci-course-python/blob/be038b430b599df713ee9de01ef54290306d1671/A1assignment/perceptron_rosenblatt.py), pinned commit **`be038b430b599df713ee9de01ef54290306d1671`**. Patient splitting, transforms, artifacts and reports are NeoPRISM adapters, not reference-course behaviour. Attribution is retained in [third-party notices](../THIRD_PARTY_NOTICES.md).

For encoded `x` with `N` coordinates, signed `y ∈ {-1,+1}`:

```mermaid
flowchart TD
  Z[Zero weights / fixed supplied example order] --> V[Signed potential: y times dot product]
  V --> Q{Potential at or below threshold?}
  Q -->|yes| U[Add y*x/N / increment pattern strength and updates]
  Q -->|no| E[Next example]
  U --> E
  E --> F{Complete epoch?}
  F -->|no| V
  F -->|yes| S{Every signed margin strictly positive?}
  S -->|yes| C[Converged]
  S -->|no / budget remains| V
  S -->|no / budget exhausted| X[Not converged]
```

- Default **homogeneous**, no extra bias/intercept. `clamped=True` appends constant `+1`, uses **N+1 coordinates and denominator N+1**, including bias. Caller inputs stay unchanged; patient artifact stores final coordinate separately as `bias`.
- N counts transformed coordinates, including one-hot/missingness terms, not raw columns. Strengths count **pattern updates**, not feature importance.
- Any finite threshold, including negative, is accepted for parity. Update violations and strict-positive stopping are independent: convergence can coexist with positive-threshold violations; negative thresholds may prevent all initial updates.
- Prediction uses `+1` at score `>=0`, otherwise `-1`; a zero margin still fails convergence. Budget exhaustion does not prove nonseparability.

### Python API

```python
from src.models.rosenblatt_perceptron.core import train_rosenblatt

result = train_rosenblatt(
    [([1.0, 0.0], 1), ([0.0, 1.0], -1)],
    max_epochs=100, threshold=0.0, clamped=False,
)
assert result == ([0.5, -0.5], 1, 2, True, [1, 1])
```

Returns `(weights, epochs, updates, converged, strengths)`. `train(X,y,*,epochs=100,threshold=0.0,clamped=False)` wraps the same loop and returns `(Perceptron, stats)` with history. Neither kernel splits, preprocesses or shuffles data.

## Patient workflow

```bash
uv run python -m src.cli rosenblatt-train --input path/to/patients_labeled.csv --output path/to/rosenblatt --train-fraction 0.8 --seed 2026 --max-epochs 100
uv run python -m src.cli rosenblatt-predict --model path/to/rosenblatt/model.json --input path/to/patients_unlabeled.csv --output path/to/predictions.csv
```

`--help` owns the option reference. `--seed` controls the patient split/resulting order, **never epoch reshuffling**. Budget 100 follows the low-level reference; the course study CLI's `N*nD` independent-trial default is not a patient-count rule. `--threshold` controls updates, not stopping; `--clamped` explicitly enables affine mode.

| Target | Adapter / interpretation |
|---|---|
| `aki_label` (default) | Binary course learner; `-1` No AKI, `+1` AKI |
| `mortality_label` | Binary course learner; `-1` No mortality, `+1` Mortality |
| `favourable_label` | Binary course learner; `-1` Unfavourable, `+1` Favourable |
| `aki_stage` | Four independent one-vs-rest fits; largest raw score wins, ties `[0,1,2,3]` |

All four model targets are implemented; recorded `B_i`/`D_i`/`G_i` bits and outcome metadata are not predictors or targets. Unknown eligibility is target-specific. Stage scores are not mutually calibrated probabilities; one-vs-rest is a modelling assumption, not clinical validation. Shared [split/transforms, outputs and exact aggregate metrics](classification-models.md) apply. Binary inference exports a target-aware `decision_score`; stage inference exports `decision_score_<stage>`. Frozen inference never refits, needs no clinical truth and does not start/import Ray.

## Migration from the earlier adaptation

- New training is homogeneous; request `--clamped`, `clamped=True` or XML `clamped=true` for a bias. This is course N+1 normalization, not the earlier separate-bias/N update.
- Remove Rosenblatt `--learning-rate` / XML `learning_rate`; custom rates are rejected. Direct `train()` no longer accepts `learning_rate`, `shuffle`, `seed`. Patient `fit()` retains its **split** seed. Other learners' rate options are unchanged.
- Existing schema-version-1 JSON weights/bias remain usable for inference; targetless legacy binary artifacts mean AKI. Loading does not retrain/relabel old models or turn old metrics into course-parity evidence.
- Training metadata records `clamped`, effective dimensions, fixed order, derived learning rate and strengths aligned to `split.json`. [Epoch plots](model-plots.md) distinguish threshold violations from nonpositive margins.

`tests/fixtures/nnci_rosenblatt_reference.py` is the unchanged test-only oracle. Parity tests compare exact, not rounded results across dimensions, budgets, thresholds and clamped/homogeneous modes. No runtime dependency on the course repository. Synthetic parity is not clinical validation; calibration, dynamic prediction and pooled repeated-episode splitting need separate study design.
