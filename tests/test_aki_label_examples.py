from pathlib import Path

from src.preprocessing.inputsModel.label_strategy import LabelSettings, resolve_labels
from src.preprocessing.inputsModel.outcomes import OutcomeConfig


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "aki-labels"
PATIENTS = [f"synthetic_{number:03d}" for number in range(1, 6)]


def test_synthetic_external_aki_and_mortality_examples_resolve_as_documented():
    outcomes = OutcomeConfig(
        mortality_window_hours=24,
        evidence_csv=EXAMPLES / "reviewed-outcome-evidence.csv",
    )
    examples = (
        ("external-binary-labels.csv", "binary", "aki_label", {
            "synthetic_001": (1, 1, None, 0),
            "synthetic_002": (0, 0, None, 1),
            "synthetic_003": (None, 0, None, None),
            "synthetic_004": (None, None, None, None),
            "synthetic_005": (None, 1, None, 0),
        }),
        ("external-kdigo-stages.csv", "kdigo_stage", "aki_stage", {
            "synthetic_001": (1, 1, 2, 0),
            "synthetic_002": (0, 0, 0, 1),
            "synthetic_003": (1, 0, 3, 0),
            "synthetic_004": (None, None, None, None),
            "synthetic_005": (None, 1, None, 0),
        }),
    )

    for filename, kind, column, expected in examples:
        settings = LabelSettings(
            source="external",
            csv_path=EXAMPLES / filename,
            column=column,
            kind=kind,
            outcomes=outcomes,
        )
        actual = resolve_labels(EXAMPLES, PATIENTS, settings)

        for patient, values in expected.items():
            row = actual[patient]
            assert (
                row["B_i"],
                row["D_i"],
                row["aki_stage"],
                row["G_i"],
            ) == values
