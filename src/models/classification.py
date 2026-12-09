"""Patient-level orchestration shared by classification baselines."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

from src.models.contracts import (
    TARGET_DISPLAY_NAMES,
    TARGETS,
    artifact_target,
    is_binary_target,
    is_forbidden_predictor,
    target_semantics,
)
from src.models.data import (
    UNKNOWN,
    Transformer,
    read_matrix,
    select_evidence_cohort,
    split_rows,
)
from src.models.evaluation.cohort_summary import summarize_cohort
from src.models.evaluation.report import save_classification_report
from src.models.factory import restore_model
from src.models.rosenblatt_perceptron.core import train as train_rosenblatt
from src.models.rosenblatt_perceptron.execution.predict import (
    predict_csv as predict_rosenblatt,
)
from src.models.rosenblatt_perceptron.ovr import train_one_vs_rest
from src.models.rosenblatt_perceptron.plots.charts import save_training_plots
from src.models.rosenblatt_perceptron.validation.report import save_report

MODEL_TYPES = (
    "rosenblatt_perceptron",
    "logistic_regression",
    "multilayer_perceptron",
    "multi_output_perceptron",
)


def _model_constructor(
    kind,
    width,
    classes,
    seed,
    l2,
    hidden_layers,
    activation,
    hidden_activations,
    init_methods,
):
    """Return model-specific constructor settings and validate MLP options."""
    if kind == "logistic_regression":
        return {"l2": l2, "seed": seed}
    if l2 != 0:
        raise ValueError("l2 is currently supported only by logistic regression")
    if kind == "multi_output_perceptron":
        return {"seed": seed}
    if hidden_activations is not None:
        if activation is not None:
            raise ValueError("Use activation or hidden_activations, not both")
        activations = list(hidden_activations)
        if len(activations) != len(hidden_layers):
            raise ValueError(
                "hidden_activations must have one activation per hidden layer"
            )
    else:
        activations = ["relu" if activation is None else activation] * len(
            hidden_layers
        )
    return {
        "shape": [width, *hidden_layers, len(classes)],
        "activation_functions": [*activations, "softmax"],
        "init_methods": init_methods,
        "seed": seed,
    }


def _save_history(history, output):
    """Write epoch metrics to CSV and a dual-axis Plotly HTML chart."""
    with (output / "history.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "loss", "accuracy"])
        writer.writeheader()
        writer.writerows(history)
    import plotly.graph_objects as go

    figure = go.Figure()
    figure.add_scatter(
        x=[row["epoch"] for row in history],
        y=[row["loss"] for row in history],
        name="Training loss",
    )
    figure.add_scatter(
        x=[row["epoch"] for row in history],
        y=[row["accuracy"] for row in history],
        name="Training accuracy",
        yaxis="y2",
    )
    figure.update_layout(
        template="plotly_dark",
        title="Training history (not validation)",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        yaxis2={
            "title": "Accuracy",
            "overlaying": "y",
            "side": "right",
            "range": [0, 1],
        },
    )
    figure.write_html(output / "training.html", include_plotlyjs=True)


def _write_predictions(
    path, ids, predictions, probabilities, classes, truth=None, *, probabilistic=True
):
    """Write patient predictions, optional truth, and class scores to CSV."""
    fields = [
        "patient_id",
        *(["true_label"] if truth is not None else []),
        "predicted_label",
        *[
            f"{'probability' if probabilistic else 'score'}_{label}"
            for label in classes
        ],
    ]
    with Path(path).open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for index, patient_id in enumerate(ids):
            writer.writerow(
                [
                    patient_id,
                    *([truth[index]] if truth is not None else []),
                    int(predictions[index]),
                    *map(float, probabilities[index]),
                ]
            )


def _configured_training(model_type, model_config, profile, overrides):
    """Resolve defaults, overrides, and optional INI profile settings."""
    values = {
        "epochs": 1000,
        "learning_rate": 0.05,
        "batch_size": 32,
        "tolerance": 0.0,
        "l2": 0.0,
        "hidden_layers": (16,),
        "activation": None,
        "hidden_activations": None,
        "init_methods": None,
    }
    if model_config is None:
        if profile is not None:
            raise ValueError("profile requires model_config")
        if model_type == "multi_output_perceptron" and any(
            value is not None
            for key, value in overrides.items()
            if key not in {"epochs", "learning_rate"}
        ):
            raise ValueError(
                "multi_output_perceptron supports only online epochs and learning_rate options"
            )
        values.update(
            {key: value for key, value in overrides.items() if value is not None}
        )
        return values, {}
    if any(value is not None for value in overrides.values()):
        raise ValueError(
            "Model INI is authoritative; cannot combine it with architecture or training overrides"
        )
    from src.models.config import (
        LogisticSettings,
        MLPSettings,
        load_classifier_settings,
    )

    settings = load_classifier_settings(
        model_config, model_type=model_type, profile=profile
    )
    model = settings.model
    values.update(asdict(model.training))
    if isinstance(model, MLPSettings):
        values.update(
            hidden_layers=model.hidden_layers,
            hidden_activations=model.hidden_activations,
            init_methods=model.init_methods,
        )
    elif isinstance(model, LogisticSettings):
        values["l2"] = model.l2
    return values, asdict(settings.ray)


def _save_rosenblatt_report(output, ids, truth, predictions, scores, target):
    """Keep legacy AKI diagnostics without mislabeling other binary endpoints."""
    options = {
        "labels": TARGETS[target],
        "label_names": TARGET_DISPLAY_NAMES[target],
    }
    if target == "aki_label" or not is_binary_target(target):
        return save_report(
            output, ids, truth, predictions, scores,
            score_labels=None if is_binary_target(target) else TARGETS[target],
            **options,
        )
    metrics = save_classification_report(output, truth, predictions, scores=scores, **options)
    with (output / "predictions.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["patient_id", "true_label", "predicted_label", "decision_score"])
        writer.writerows(zip(ids, truth, predictions, scores))
    return metrics


def _persist_target_metrics(output, metrics, target):
    """Write explicit endpoint semantics and generic positive-class metric names."""
    aliases = {} if target == "aki_label" else {
        "precision_aki": "precision_positive",
        "recall_aki_sensitivity": "recall_positive_sensitivity",
        "f1_aki": "f1_positive",
        "support_no_aki": "support_negative",
        "support_aki": "support_positive",
    }
    metrics = {aliases.get(key, key): value for key, value in metrics.items()}
    metrics.update(target_column=target, target_semantics=target_semantics(target))
    (output / "validation/metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf8"
    )
    return metrics


def _class_support(values, target):
    """Count actual labeled support for every declared target class."""
    return {str(label): values.count(label) for label in TARGETS[target]}


def _assessment_metadata(rows):
    """Collect unique assessment policies and provenance without patient records."""
    fields = ("assessment", "assessment_provenance")
    if not any(field in row for row in rows for field in fields):
        return None
    return {
        field: sorted({
            value.strip()
            for row in rows
            if (value := (row.get(field) or "").strip()).casefold() not in UNKNOWN
        })
        for field in fields
    }


def fit(
    matrix,
    output_dir,
    *,
    model_type,
    target_column="aki_label",
    features=None,
    train_fraction=0.8,
    seed=2026,
    epochs=None,
    learning_rate=None,
    batch_size=None,
    tolerance=None,
    l2=None,
    hidden_layers=None,
    activation=None,
    hidden_activations=None,
    init_methods=None,
    model_config=None,
    profile=None,
    threshold=0.0,
    clamped=False,
    evidence_filter="all",
):
    """Train a classifier, evaluate its holdout, and save model artifacts."""
    if model_type not in MODEL_TYPES:
        raise ValueError("Unknown model type")
    binary_rosenblatt = model_type == "rosenblatt_perceptron"
    if binary_rosenblatt and learning_rate is not None:
        raise ValueError(
            "Rosenblatt uses a fixed dimension-normalized learning rate; remove learning_rate"
        )
    if not binary_rosenblatt and clamped:
        raise ValueError("clamped is supported only by the Rosenblatt model")
    if binary_rosenblatt and target_column not in TARGETS:
        raise ValueError("The Rosenblatt model requires a supported target")
    if not binary_rosenblatt and threshold != 0:
        raise ValueError("threshold is supported only by the Rosenblatt model")
    if binary_rosenblatt and (model_config is not None or profile is not None):
        raise ValueError(
            "Model INI profiles are not used by the course Rosenblatt model"
        )
    values, ray_options = _configured_training(
        model_type,
        model_config,
        profile,
        {
            "epochs": epochs,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "tolerance": tolerance,
            "l2": l2,
            "hidden_layers": hidden_layers,
            "activation": activation,
            "hidden_activations": hidden_activations,
            "init_methods": init_methods,
        },
    )
    epochs, learning_rate = values["epochs"], values["learning_rate"]
    batch_size, tolerance = values["batch_size"], values["tolerance"]
    l2, hidden_layers = values["l2"], values["hidden_layers"]
    activation, hidden_activations = values["activation"], values["hidden_activations"]
    init_methods = values["init_methods"]
    probabilistic = model_type != "multi_output_perceptron"
    rows, features = read_matrix(matrix, target_column=target_column, features=features)
    cohort_summary = summarize_cohort(rows, features)
    assessment_metadata = _assessment_metadata(rows)
    if assessment_metadata is not None:
        cohort_summary["research_metadata"] = {"assessment": assessment_metadata}
    rows, excluded_evidence = select_evidence_cohort(rows, evidence_filter)
    training, validation, excluded_unlabeled = split_rows(
        rows, train_fraction, seed, target_column=target_column
    )
    transformer = Transformer.fit(training, features)
    x, xv = transformer.transform(training), transformer.transform(validation)
    y = [int(row[target_column]) for row in training]
    truth = [int(row[target_column]) for row in validation]
    class_support = {
        "all_labeled": _class_support(y + truth, target_column),
        "training": _class_support(y, target_column),
        "validation": _class_support(truth, target_column),
    }
    missing_target_classes = [
        int(label) for label, count in class_support["all_labeled"].items() if count == 0
    ]
    probabilities = None
    if binary_rosenblatt and is_binary_target(target_column):
        model, stats = train_rosenblatt(
            x,
            y,
            epochs=epochs,
            threshold=threshold,
            clamped=clamped,
        )
        history = stats.pop("history")
        artifact = {
            "schema_version": 1,
            "model_type": "binary_rosenblatt_perceptron",
            "labels": target_semantics(target_column)["labels"],
            "weights": model.weights,
            "bias": model.bias,
            "threshold": model.threshold,
        }
        scores = [model.score(row) for row in xv]
        predictions = [1 if score >= 0 else -1 for score in scores]
    elif binary_rosenblatt:
        model, class_statistics = train_one_vs_rest(
            x,
            y,
            TARGETS[target_column],
            epochs=epochs,
            threshold=threshold,
            clamped=clamped,
        )
        history = []
        class_training = []
        for label, class_stats in zip(model.classes, class_statistics):
            history.append(class_stats.pop("history"))
            class_training.append(
                {
                    "label": label,
                    "epochs_run": class_stats["epochs_run"],
                    "updates": class_stats["updates"],
                    "converged": class_stats["converged"],
                }
            )
        stats = {
            "epochs_run": max(item["epochs_run"] for item in class_training),
            "max_epochs": epochs,
            "learning_rate": class_statistics[0]["learning_rate"],
            "seed": seed,
            "execution": "local_one_vs_rest",
            "loss": "one_vs_rest_margin_updates",
            "threshold": threshold,
            "clamped": clamped,
            "class_training": class_training,
        }
        artifact = {
            "schema_version": 1,
            "model_type": "multiclass_rosenblatt_perceptron",
            "target_column": target_column,
            **model.to_dict(),
        }
        scores = model.decision_function(xv)
        predictions = model.predict(xv)
    else:
        from src.models.ray_backend import fit_with_ray

        constructor = _model_constructor(
            model_type,
            len(x[0]),
            sorted(set(y)),
            seed,
            l2,
            hidden_layers,
            activation,
            hidden_activations,
            init_methods,
        )
        rate = 0.05 if learning_rate is None else learning_rate
        fit_options = {"epochs": epochs, "learning_rate": rate}
        if model_type != "multi_output_perceptron":
            fit_options.update(batch_size=batch_size, tolerance=tolerance)
        payload, execution = fit_with_ray(
            model_type, x, y, constructor, fit_options, **ray_options
        )
        model = restore_model(model_type, payload)
        history = model.history_
        stats = {
            "epochs_run": len(history),
            "max_epochs": epochs,
            "learning_rate": rate,
            "seed": seed,
            "execution": execution,
            "loss": "cross_entropy" if probabilistic else "mistake_rate",
        }
        if probabilistic:
            stats.update(batch_size=batch_size, tolerance=tolerance)
        else:
            stats.update(updates=model.updates_, converged=model.converged_)
        artifact = {
            "schema_version": 1,
            "model_type": model_type,
            "target_column": target_column,
            "model": model.to_dict(),
        }
        probabilities = (
            model.predict_proba(xv) if probabilistic else model.decision_function(xv)
        )
        predictions = model.predict(xv)
    split_counts = {
        "training_patients": len(training),
        "validation_patients": len(validation),
        "excluded_evidence": excluded_evidence,
        "excluded_unlabeled": excluded_unlabeled,
    }
    stats.update(
        {
            "train_fraction": train_fraction,
            "seed": seed,
            **split_counts,
            "evidence_filter": evidence_filter,
            "class_support": class_support,
            "target_class_coverage": "partial" if missing_target_classes else "complete",
            "missing_target_classes": missing_target_classes,
            **({"assessment_metadata": assessment_metadata}
               if assessment_metadata is not None else {}),
        }
    )
    artifact.update(
        target_column=target_column,
        target_semantics=target_semantics(target_column),
        transformer=transformer.to_dict(),
        training=stats,
        **({"research_metadata": {"assessment": assessment_metadata}}
           if assessment_metadata is not None else {}),
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "cohort_summary.json").write_text(
        json.dumps(cohort_summary, indent=2, allow_nan=False), encoding="utf8"
    )
    for name in (
        "roc_curve.png",
        "precision_recall_curve.png",
        "classification_metrics.png",
    ):
        (output / "validation/plots" / name).unlink(missing_ok=True)
    ids = [row["patient_id"] for row in validation]
    if binary_rosenblatt:
        if is_binary_target(target_column):
            save_training_plots(history, output / "plots/convergence")
        else:
            for label, class_history in zip(TARGETS[target_column], history):
                save_training_plots(
                    class_history, output / f"plots/convergence/stage_{label}"
                )

        metrics = _save_rosenblatt_report(
            output / "validation",
            ids,
            truth,
            predictions,
            scores,
            target_column,
        )
    else:
        assert probabilities is not None
        _save_history(history, output)
        classes = sorted(set(y))
        scores = (
            (
                probabilities[:, classes.index(1)]
                if probabilistic
                else probabilities[:, classes.index(1)]
                - probabilities[:, classes.index(-1)]
            ).tolist()
            if is_binary_target(target_column)
            else probabilities
        )
        metrics = save_classification_report(
            output / "validation",
            truth,
            predictions,
            labels=TARGETS[target_column],
            scores=scores,
            score_kind="probability" if probabilistic else "decision_score",
            score_labels=classes if not is_binary_target(target_column) else None,
            label_names=TARGET_DISPLAY_NAMES[target_column],
        )
        _write_predictions(
            output / "validation/predictions.csv",
            ids,
            predictions,
            probabilities,
            classes,
            truth,
            probabilistic=probabilistic,
        )
    metrics = _persist_target_metrics(output, metrics, target_column)
    (output / "model.json").write_text(
        json.dumps(artifact, indent=2, allow_nan=False), encoding="utf8"
    )
    (output / "split.json").write_text(
        json.dumps(
            {
                "training_patient_ids": [row["patient_id"] for row in training],
                "validation_patient_ids": ids,
                "excluded_evidence": split_counts["excluded_evidence"],
                "excluded_unlabeled": split_counts["excluded_unlabeled"],
                "evidence_filter": evidence_filter,
                "class_support": class_support,
                "target_class_coverage": "partial" if missing_target_classes else "complete",
                "missing_target_classes": missing_target_classes,
            },
            indent=2,
        ),
        encoding="utf8",
    )
    return {
        "artifact": str(output / "model.json"),
        "metrics": metrics,
        "training": stats,
    }


def load_artifact(path):
    """Load and validate a saved classifier, transformer, and target."""
    payload = json.loads(Path(path).read_text(encoding="utf8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported model artifact schema")
    kind = payload.get("model_type")
    if kind not in MODEL_TYPES or kind == "rosenblatt_perceptron":
        raise ValueError("Unsupported model type")
    try:
        target = artifact_target(payload)
        transformer = Transformer.from_dict(payload["transformer"])
        if any(is_forbidden_predictor(key) for key in transformer.features):
            raise ValueError("Artifact contains outcome predictors")
        model = restore_model(kind, payload["model"])
        classes = model.classes_.tolist()
        if not set(classes).issubset(TARGETS[target]) or len(classes) < 2:
            raise ValueError("Model classes do not match target")
        if kind == "multi_output_perceptron":
            model.decision_function([transformer.transform_one({})])
        else:
            model.predict_proba([transformer.transform_one({})])
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("Malformed model artifact") from error
    return model, transformer, target


def predict_csv(artifact, input_csv, output_csv, *, expected_type=None):
    """Apply a saved model to CSV rows and write patient-level predictions."""
    payload = json.loads(Path(artifact).read_text(encoding="utf8"))
    kind = payload.get("model_type") if isinstance(payload, dict) else None
    canonical = (
        "rosenblatt_perceptron"
        if kind
        in {"binary_rosenblatt_perceptron", "multiclass_rosenblatt_perceptron"}
        else kind
    )
    if expected_type is not None and canonical != expected_type:
        raise ValueError("Artifact model type does not match the prediction command")
    if canonical == "rosenblatt_perceptron":
        return predict_rosenblatt(artifact, input_csv, output_csv)
    model, transformer, target = load_artifact(artifact)
    rows, _ = read_matrix(
        input_csv,
        target_column=target,
        features=transformer.features,
        require_target=False,
    )
    if not rows:
        raise ValueError("Novel matrix contains no patients")
    x = transformer.transform(rows)
    probabilistic = canonical != "multi_output_perceptron"
    probabilities = (
        model.predict_proba(x) if probabilistic else model.decision_function(x)
    )
    predictions = model.predict(x)
    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_predictions(
        output,
        [row["patient_id"] for row in rows],
        predictions,
        probabilities,
        model.classes_.tolist(),
        probabilistic=probabilistic,
    )
    return len(rows)
