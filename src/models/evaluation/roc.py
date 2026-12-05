"""Continuous-score ROC curves and self-contained HTML reports."""

import html
import math
from itertools import pairwise
from pathlib import Path


def _curve(y_true, scores, positive_label):
    """Return tie-grouped empirical ROC coordinates and trapezoidal AUC for one positive
    label, or None without both positive and negative examples.
    """
    positive = [value == positive_label for value in y_true]
    positives = sum(positive)
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        return None

    points = [(0.0, 0.0)]
    true_positive = false_positive = 0
    thresholds = sorted({float(value) for value in scores}, reverse=True)
    for threshold in thresholds:
        for actual, score in zip(positive, scores):
            if float(score) == threshold:
                if actual:
                    true_positive += 1
                else:
                    false_positive += 1
        points.append((false_positive / negatives, true_positive / positives))

    area = sum(
        (x2 - x1) * (y1 + y2) / 2
        for (x1, y1), (x2, y2) in pairwise(points)
    )
    return {
        "auc": float(area),
        "positive_count": positives,
        "negative_count": negatives,
        "false_positive_rate": [x for x, _ in points],
        "true_positive_rate": [y for _, y in points],
    }


def compute_roc(y_true, scores, *, labels, score_kind="decision_score", score_labels=None):
    """Validate validation labels/scores and return binary or macro one-vs-rest ROC curves and AUCs."""
    labels = list(labels)
    if score_kind not in {"probability", "decision_score"}:
        raise ValueError("score_kind must be probability or decision_score")
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("ROC labels must be nonempty and distinct")
    y_true = list(y_true)
    if not y_true:
        raise ValueError("score length mismatch or empty truth")
    if any(value not in labels for value in y_true):
        raise ValueError("truth contains a label outside the declared ROC labels")
    try:
        raw_scores = scores.tolist() if callable(getattr(scores, "tolist", None)) else list(scores)
        raw_scores = [
            value.tolist() if callable(getattr(value, "tolist", None)) else value
            for value in raw_scores
        ]
    except (TypeError, ValueError):
        raise ValueError("scores must be a rectangular numeric array") from None
    if not raw_scores or len(raw_scores) != len(y_true):
        raise ValueError("score length mismatch with truth")
    matrix = isinstance(raw_scores[0], (list, tuple))
    try:
        score_rows = (
            [list(row) for row in raw_scores]
            if matrix
            else [[value] for value in raw_scores]
        )
        column_count = len(score_rows[0])
        if column_count == 0 or any(len(row) != column_count for row in score_rows):
            raise ValueError
        score_rows = [[float(value) for value in row] for row in score_rows]
    except (TypeError, ValueError, OverflowError):
        raise ValueError("scores must be a rectangular numeric array") from None
    if any(not math.isfinite(value) for row in score_rows for value in row):
        raise ValueError("score values must be finite and nonempty")
    if score_kind == "probability" and any(
        value < 0 or value > 1 for row in score_rows for value in row
    ):
        raise ValueError("probability scores must be within [0, 1]")
    if not matrix:
        if len(labels) != 2:
            raise ValueError("one-dimensional scores require exactly two labels")
        score_labels = [labels[-1]]
    elif score_labels is None:
        if column_count > len(labels):
            raise ValueError("score columns do not match declared labels")
        if column_count < len(labels):
            raise ValueError("truncated score matrices require explicit score_labels")
        score_labels = labels
    else:
        score_labels = list(score_labels)
    if (
        column_count != len(score_labels)
        or len(set(score_labels)) != len(score_labels)
        or any(label not in labels for label in score_labels)
    ):
        raise ValueError("score labels must uniquely match score columns")
    if matrix and not set(y_true).issubset(score_labels):
        raise ValueError("score_labels must cover every observed truth class")

    scores_by_label = {
        label: [row[index] for row in score_rows]
        for index, label in enumerate(score_labels)
    }
    per_class = []
    undefined = []
    for label in labels:
        if label not in scores_by_label:
            undefined.append(label)
            continue
        curve = _curve(y_true, scores_by_label[label], label)
        if curve is None:
            undefined.append(label)
            continue
        per_class.append({"label": label, **curve})

    aucs = [entry["auc"] for entry in per_class]
    macro_auc = math.fsum(aucs) / len(aucs) if aucs else None
    binary = not matrix
    roc = {
        "score_kind": score_kind,
        "average": "binary" if binary else "macro_ovr",
        "macro_auc": macro_auc,
        "per_class": per_class,
        "undefined_labels": undefined,
    }
    if binary:
        roc["positive_label"] = labels[-1]
    return roc


def _display_name(label, names):
    """Choose a supplied descriptive label, fall back to Stage 0-3 for integer stages,
    otherwise use the label text.
    """
    if label in names and names[label] != str(label):
        return names[label]
    if isinstance(label, int) and 0 <= label <= 3:
        return f"Stage {label}"
    return str(label)


def write_roc_html(path, roc, *, labels, label_names=None):
    """Write an accessible static SVG ROC report for roc at path, naming curves from labels and optional label_names."""
    labels = list(labels)
    names = {label: str(name) for label, name in zip(labels, label_names or [])}
    colors = ["#4e9bff", "#e57c59", "#56bd8b", "#c08df2", "#e2bc57", "#56c9c9"]
    curves = roc["per_class"]
    display_curves = [
        (curve, html.escape(_display_name(curve["label"], names)), colors[i % len(colors)])
        for i, curve in enumerate(curves)
    ]
    note = (
        "Predicted probabilities."
        if roc["score_kind"] == "probability"
        else "Uncalibrated decision scores; these are not probabilities."
    )
    average = "Binary" if roc["average"] == "binary" else "Macro OVR"
    auc_text = "undefined" if roc["macro_auc"] is None else f"{roc['macro_auc']:.4f}"
    output = [
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\">",
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">",
        "<title>Validation ROC curves</title>",
        (
            "<style>body{font:15px system-ui,sans-serif;color:#20242b;margin:1.5rem;max-width:900px}"
            "svg{width:100%;height:auto}.axis{stroke:#666;stroke-width:1}.grid{stroke:#ddd;stroke-width:1}"
            ".curve{fill:none;stroke-width:3}.legend{margin:.5rem 0}.note{color:#555}</style>"
        ),
        "<h1>Validation ROC curves</h1>",
        f"<p>{html.escape(average)} AUC (AUROC): <strong>{auc_text}</strong></p>",
        f"<p class=\"note\">{html.escape(note)}</p>",
    ]
    if display_curves:
        output.append(
            "<svg viewBox=\"0 0 640 440\" role=\"img\" aria-label=\"ROC curves, "
            "false positive rate versus true positive rate\">"
        )
        output.extend(
            [
                "<line class=\"grid\" x1=\"70\" y1=\"350\" x2=\"570\" y2=\"50\" stroke-dasharray=\"5 5\"/>",
                "<line class=\"axis\" x1=\"70\" y1=\"350\" x2=\"570\" y2=\"350\"/>",
                "<line class=\"axis\" x1=\"70\" y1=\"350\" x2=\"70\" y2=\"50\"/>",
                "<text x=\"300\" y=\"410\" text-anchor=\"middle\">False positive rate</text>",
                "<text x=\"18\" y=\"205\" transform=\"rotate(-90 18 205)\" text-anchor=\"middle\">True positive rate</text>",
            ]
        )
        for index, (curve, name, color) in enumerate(display_curves):
            points = " ".join(
                f"{70 + 500 * x:.2f},{350 - 300 * y:.2f}"
                for x, y in zip(curve["false_positive_rate"], curve["true_positive_rate"])
            )
            output.append(
                f"<polyline class=\"curve\" stroke=\"{color}\" points=\"{points}\"/>"
            )
            output.append(
                f"<text x=\"85\" y=\"{75 + index * 24}\" fill=\"{color}\">"
                f"{name} (AUC {curve['auc']:.4f})</text>"
            )
        output.append("</svg>")
    else:
        output.append("<p>ROC unavailable: validation data lacks both classes.</p>")
    if roc["average"] == "macro_ovr":
        output.append("<p>Macro OVR AUROC averages defined one-vs-rest curves only.</p>")
    Path(path).write_text("\n".join([*output, "</html>"]), encoding="utf8")
