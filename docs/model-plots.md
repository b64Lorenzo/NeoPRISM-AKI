# Model plots

## Rosenblatt training diagnostics

Binary training writes `plots/convergence/epoch_history.csv`; `aki_stage` writes one history per `plots/convergence/stage_<label>/`. Matplotlib adds `updates_by_epoch.png`, `violations_by_epoch.png`, `accuracy_by_epoch.png`, `loss_by_epoch.png`, `margin_by_epoch.png`.

| Diagnostic | Meaning |
|---|---|
| `violations` | Signed potential ≤ configured **update threshold** |
| `nonpositive_margins` | Signed margin ≤ 0; convergence requires zero |
| `training_accuracy` | Strict positive-margin fraction; zero ties do not count |
| Loss | Training mean `max(0, -y*score)` |
| Strengths | Per-training-pattern update counts, not feature importance |

A positive threshold can leave violations after convergence. Held-out binary decisions still map score zero to `+1`. Training uses fixed order and `y*x/N`, or N+1 with explicit clamping; [exact reference and migration](rosenblatt-perceptron.md).

## Held-out evaluation

Every validation report writes self-contained `validation/roc_curve.html` and confusion-matrix CSV/HTML. With matplotlib, binary reports also write `validation/plots/classification_metrics.png`; ROC/precision-recall PNGs require both classes. Stage reports do not create binary-only precision-recall plots; macro AUROC averages defined one-vs-rest curves, excluding/reporting undefined classes.

Rosenblatt curves use **uncalibrated linear scores**, not probabilities. Training curves are in-sample, never generalisation evidence. [Classification reports](classification-models.md#artifacts-and-interpretation) cover shared outputs, exact aggregate counts and limitations. Matplotlib is optional for chart rendering; without it, metrics/JSON/CSV/HTML remain available.
