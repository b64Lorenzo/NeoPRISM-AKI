"""Reusable CSV, JSON and self-contained interactive confusion-matrix reports."""

import csv
import html
import json
from pathlib import Path

from src.utils.privacy import MINIMUM_PUBLIC_COUNT

from .metrics import classification_metrics, evaluate_binary
from .roc import compute_roc, write_roc_html


def _suppress_unsafe_counts(report):
    """Complementarily suppress a confusion table with any small cell."""
    matrix = report["confusion_matrix"]
    if all(
        count >= MINIMUM_PUBLIC_COUNT
        for row in matrix
        for count in row
    ):
        return False

    size = len(report["labels"])
    report["confusion_matrix"] = [[None] * size for _ in range(size)]
    for item in report["per_class"]:
        for key in ("support", "precision", "recall", "f1"):
            item[key] = None
    for key in (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "balanced_accuracy",
        "tn",
        "fp",
        "fn",
        "tp",
        "precision_aki",
        "recall_aki_sensitivity",
        "specificity",
        "f1_aki",
        "negative_predictive_value",
        "support_no_aki",
        "support_aki",
        "roc_auc",
    ):
        if key in report:
            report[key] = None
    if report.get("roc") is not None:
        roc = report["roc"]
        report["roc"] = {
            "score_kind": roc["score_kind"],
            "average": roc["average"],
            "macro_auc": None,
            "per_class": [],
            "undefined_labels": [],
            "suppressed": True,
            **({"positive_label": roc["positive_label"]}
               if "positive_label" in roc else {}),
        }
    report["privacy_suppressed"] = True
    report["privacy_suppression_reason"] = "small_or_complementary_confusion_cell"
    return True


def _write_suppressed_html(path, title):
    """Replace a plot with a count-free explanation when its source is unsafe."""
    path.write_text(
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\">"
        f"<title>{html.escape(title)}</title><h1>{html.escape(title)}</h1>"
        "<p>Suppressed: at least one count is below the public reporting threshold. "
        "The report is withheld to prevent complementary disclosure.</p></html>",
        encoding="utf-8",
    )


def _write_suppressed_png(path, title):
    """Overwrite an unsafe plot with a count-free placeholder, if matplotlib exists."""
    path.unlink(missing_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.axis("off")
    axis.text(
        0.5,
        0.5,
        "Counts suppressed\nSmall-cell privacy threshold",
        ha="center",
        va="center",
        wrap=True,
    )
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_classification_report(
    path,
    y_true,
    y_pred,
    *,
    labels,
    scores=None,
    label_names=None,
    score_kind="decision_score",
    score_labels=None,
):
    """Compute metrics and write JSON, CSV and HTML confusion reports plus optional
    score-based ROC and matplotlib PNG; return the metrics dictionary.
    """
    y_true = list(y_true)
    labels = list(labels)
    names = list(label_names) if label_names is not None else [str(v) for v in labels]
    if len(names) != len(labels):
        raise ValueError("Label names must match label order")
    roc = (
        compute_roc(
            y_true,
            scores,
            labels=labels,
            score_kind=score_kind,
            score_labels=score_labels,
        )
        if scores is not None
        else None
    )
    report = (
        evaluate_binary(y_true, y_pred)
        if labels == [-1, 1]
        else classification_metrics(y_true, y_pred, labels=labels)
    )
    if roc is not None:
        report["roc"] = roc
        report["roc_auc"] = roc["macro_auc"]
    privacy_suppressed = _suppress_unsafe_counts(report)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    (path / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )
    roc_path = path / "roc_curve.html"
    if roc is not None:
        if privacy_suppressed:
            _write_suppressed_html(roc_path, "Validation ROC curves")
        else:
            write_roc_html(
                roc_path, report["roc"], labels=labels, label_names=names
            )
    else:
        roc_path.unlink(missing_ok=True)
    with (path / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["true/predicted", *names])
        if privacy_suppressed:
            writer.writerows(
                [name, *(["SUPPRESSED"] * len(names))] for name in names
            )
        else:
            writer.writerows(
                [name, *row] for name, row in zip(names, report["confusion_matrix"])
            )

    if privacy_suppressed:
        _write_suppressed_html(path / "confusion_matrix.html", "Confusion matrix")
        _write_suppressed_png(path / "confusion_matrix.png", "Confusion matrix")
        return report

    import plotly.graph_objects as go

    figure = go.Figure(
        go.Heatmap(
            z=report["confusion_matrix"],
            x=names,
            y=names,
            colorscale="Blues",
            text=report["confusion_matrix"],
            texttemplate="%{text}",
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Confusion matrix",
        xaxis_title="Predicted label",
        yaxis_title="True label",
        template="plotly_dark",
    )
    figure.update_yaxes(autorange="reversed")
    figure.write_html(path / "confusion_matrix.html", include_plotlyjs=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return report
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(report["confusion_matrix"], cmap="Blues")
    for i, row in enumerate(report["confusion_matrix"]):
        for j, count in enumerate(row):
            ax.text(j, i, str(count), ha="center", va="center")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    fig.tight_layout()
    fig.savefig(path / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    return report
