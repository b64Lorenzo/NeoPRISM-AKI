"""Backward-compatible Rosenblatt entrypoints using shared safe data orchestration."""

from src.models.data import read_matrix
from src.models.data import split_rows as split

__all__ = ("fit", "read_matrix", "split")


def fit(
    matrix,
    output_dir,
    *,
    train_fraction=0.8,
    seed=2026,
    epochs=100,
    threshold=0.0,
    clamped=False,
    evidence_filter="all",
    target_column="aki_label",
    features=None,
):
    """Fit a binary target with the course kernel or a multiclass target with OVR.

    Shared orchestration writes the model, cohort, split and validation artifacts
    and returns the model artifact path, metrics and training metadata.
    """
    from src.models.classification import fit as fit_classifier

    return fit_classifier(
        matrix,
        output_dir,
        model_type="rosenblatt_perceptron",
        target_column=target_column,
        features=features,
        train_fraction=train_fraction,
        seed=seed,
        epochs=epochs,
        threshold=threshold,
        clamped=clamped,
        evidence_filter=evidence_filter,
    )
