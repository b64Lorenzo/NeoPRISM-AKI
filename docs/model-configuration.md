# Model INI configuration

[The commented example](../config/models.example.ini) owns the full settings/default reference. This guide covers precedence, layer-list meanings and resource/privacy limits; use command `--help` for flag-only options.

## Ownership and precedence

| Interface | Owns |
|---|---|
| CLI / XML | Matrix/output paths, target, ordered features, patient split fraction and seed |
| Model INI | Architecture, initialization, training and local Ray resources |
| Saved artifact | Inference schema, target semantics, weights and frozen transform |

```bash
uv run python -m src.cli mlp-train --config config/models.example.ini --input path/to/matrix.csv --output path/to/model
uv run python -m src.cli mlp-predict --model path/to/model/model.json --input path/to/novel.csv --output path/to/predictions.csv
```

- With `--config`, **any explicit architecture/training override fails**, even if equal to the INI. Without INI, flags/defaults remain supported and still use actual Ray.
- `--profile NAME` requires `--config`. Default profile equals command type: `multilayer_perceptron`, `multi_output_perceptron`, `logistic_regression`. Each section requires matching `model_type`; every declared profile is validated, including unused ones. No inherited settings.
- XML references use `<option name="config" value="models.example.ini"/>` and optional `profile`. Do not combine with inline training options. Enabled INIs preflight before preprocessing; disabled references are not opened and prove nothing about file validity.
- Relative CLI `--config` is cwd-relative; XML `config` is XML-relative. Relative `[ray] temp_directory` is relative to the **resolved INI directory**. No environment/tilde/interpolation expansion; parsing neither creates directories nor starts Ray.
- Prediction needs only the artifact—not the training INI, new architecture or Ray.

## Model-specific meanings

| Profile | Constraints |
|---|---|
| MLP / logistic | Positive epochs/rate/batch size; nonnegative tolerance (zero disables loss-improvement stopping); classification `output_activation=softmax`, `loss=cross_entropy` |
| MLP | Per-layer settings below; no L2 key. Numerical API regression/sigmoid modes are outside this INI contract |
| Logistic | Full K-class softmax even for K=2; nonnegative finite `l2`, bias unregularized; no hidden-layer/initializer keys |
| Hard multi-output | Positive epochs/rate only; `output_activation=linear`, `loss=mistake_rate`; rejects hidden/initializer, minibatch, tolerance and L2 settings |

Input width follows training-fitted encoding; output width follows observed classes, not hardcoded INI dimensions. Training history is not held-out performance.

### MLP layer lists

```ini
[compact_mlp]
model_type = multilayer_perceptron
hidden_layers = 16,8
hidden_activations = relu,tanh
init_methods = he,xavier,xavier
```

- `hidden_layers`: positive widths; explicitly empty means **no hidden layers**, not omitted default `16`.
- `hidden_activations`: one per hidden layer, never broadcast; `relu|leaky_relu|sigmoid|tanh|linear`. Omission supplies ReLU; empty valid only with no hidden layers; softmax is not hidden.
- `init_methods`: when supplied, one per hidden **and output** layer: `he|xavier|zero`. Even no-hidden needs one output initializer; empty is invalid. Omission selects automatic He for ReLU/leaky ReLU, Xavier otherwise. Zero may preserve hidden symmetry.

## Local Ray execution

MLP/logistic/hard multi-output patient training uses one **real local worker task** per fit—not local-mode, remote/GPU, DDP or a silent in-process fallback. More reserved CPUs do not partition data or launch experiments; resource counts are scheduling reservations, not hard thread limits.

| `[ray]` | Default / validation |
|---|---|
| `num_cpus` | `1`; positive integer |
| `cpus_per_task` | `1.0`; positive finite, ≤ `num_cpus`; fractional allowed |
| `timeout_seconds` | `300.0`; positive finite task wait |
| `temp_directory` | Empty: `neoprism-ray` below Python temp; otherwise explicitly resolved path |

Pre-existing Ray contexts are refused; owned contexts shut down on success/failure, timed-out tasks are cancelled, no retry/fallback. Telemetry defaults off unless `RAY_USAGE_STATS_ENABLED` is set. Training metadata records actual Ray version/worker and driver identity.

Windows support is beta ([platform notes](https://docs.ray.io/en/latest/ray-overview/installation.html)). Use a short approved scratch runtime path: nested session/dashboard filenames can exceed `MAX_PATH`. The adapter rejects excessive native Windows paths before startup; parsing alone does not prove startup succeeds.

The driver owns patient records/splits. Workers receive numeric arrays/settings, **still sensitive**, not source paths or patient IDs. Protect temporary/object-store data, logs and prediction/split files under approved retention/access policies. Use separate scratch `TEMP`/`TMP`/`TMPDIR` per concurrent test runner.

## Parser/API contract

UTF-8/BOM; case-sensitive sections/keys/registered values; no duplicate/unknown/wrong-model keys, `[DEFAULT]`, interpolation, includes or executable expressions. Comments belong on separate lines: inline comments are literal values. Complete ASCII numeric tokens only; real scientific notation allowed, integer exponent/fraction/underscore/boolean forms rejected. Nonfinite/out-of-range values and empty list items fail.

`src.models.config.load_classifier_settings(path, *, model_type, profile=None)` returns frozen `ClassifierSettings` (`.ray`, `.model`). Model records are `MLPSettings`, `MultiOutputSettings`, `LogisticSettings`; training records are `TrainingSettings` or `OnlineSettings`. **The loader**, not direct dataclass construction, validates. Invalid settings raise `ValueError`; file errors retain `OSError` subclasses. Loading is stdlib-only/lightweight, with no NumPy/Ray or output side effects.

[Classification and artifacts](classification-models.md) · [XML](xml-pipeline.md) · [Course Rosenblatt configuration](rosenblatt-perceptron.md)
