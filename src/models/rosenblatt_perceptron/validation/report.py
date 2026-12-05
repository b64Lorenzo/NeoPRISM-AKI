"""Write validation metrics, patient-level predictions and optional plots."""

import csv
from pathlib import Path

from src.models.evaluation.report import save_classification_report
from src.models.rosenblatt_perceptron.plots.charts import save_validation_plots


def save_report(
    path,
    patient_ids,
    y_true,
    y_pred,
    scores,
    *,
    labels=(-1, 1),
    label_names=None,
    score_labels=None,
    score_kind="decision_score",
):
    """Write shared classification reports and patient-aligned prediction CSVs, add
    optional binary diagnostic plots and return computed metrics.
    """
    labels = list(labels)
    if label_names is None and labels == [-1, 1]:
        label_names = ["No AKI (-1)", "AKI (+1)"]
    if len(patient_ids) != len(y_true) or len(scores) != len(y_true):
        raise ValueError("Report rows must be aligned")
    path = Path(path)
    report = save_classification_report(
        path,
        y_true,
        y_pred,
        labels=labels,
        scores=scores,
        score_kind=score_kind,
        label_names=label_names,
        score_labels=score_labels,
    )
    if labels == [-1, 1]:
        score_fields = ["decision_score"]
    else:
        score_fields = [f"decision_score_{label}" for label in (score_labels or labels)]
    fields = ["patient_id", "true_label", "predicted_label", *score_fields]
    with (path / "predictions.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(
            [patient_id, truth, prediction, *score_row]
            for patient_id, truth, prediction, score_row in zip(
                patient_ids,
                y_true,
                y_pred,
                scores if labels != [-1, 1] else [[score] for score in scores],
            )
        )
    if labels == [-1, 1]:
        save_validation_plots(y_true, scores, report, path / "plots")
    return report
