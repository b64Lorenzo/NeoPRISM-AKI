import csv
import json

import pytest


def test_evidence_tag_is_propagated_from_reviewed_label_csv(tmp_path):
    from src.preprocessing.inputsModel.label_strategy import (
        LabelSettings,
        resolve_labels,
    )

    labels = tmp_path / "labels.csv"
    labels.write_text(
        "patient_id,aki_label,aki_evidence\n"
        "p001,-1,scr\n"
        "p002,1,both\n"
        "p003,,unknown\n",
        encoding="utf-8",
    )

    resolved = resolve_labels(
        tmp_path,
        ["p001", "p002", "p003", "p004"],
        LabelSettings(source="external", csv_path=labels),
    )

    assert [resolved[pid]["aki_evidence"] for pid in ("p001", "p002", "p003", "p004")] == [
        "scr",
        "both",
        "unknown",
        "unknown",
    ]


def test_conflicting_or_invalid_reviewed_evidence_is_rejected(tmp_path):
    from src.preprocessing.inputsModel.label_strategy import (
        LabelSettings,
        resolve_labels,
    )

    labels = tmp_path / "labels.csv"
    labels.write_text(
        "patient_id,aki_label,aki_evidence\n"
        "p001,-1,scr\n"
        "p001,1,urine_output\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate patient_id"):
        resolve_labels(
            tmp_path,
            ["p001"],
            LabelSettings(source="external", csv_path=labels),
        )

    labels.write_text(
        "patient_id,aki_label,aki_evidence\np001,-1,measurements_present\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid AKI evidence"):
        resolve_labels(
            tmp_path,
            ["p001"],
            LabelSettings(source="external", csv_path=labels),
        )


def test_evidence_metadata_is_not_a_predictor(tmp_path):
    from src.models.data import read_matrix

    matrix = tmp_path / "matrix.csv"
    matrix.write_text(
        "patient_id,preoperative/age,aki_label,aki_stage,label_status,aki_evidence\n"
        "p001,42,-1,0,determined,scr\n",
        encoding="utf-8",
    )
    _, features = read_matrix(matrix)
    assert features == ["preoperative/age"]
    with pytest.raises(ValueError, match="cannot be predictors"):
        read_matrix(matrix, features=["aki_evidence"])


@pytest.mark.parametrize(
    "evidence_filter,expected",
    [
        ("all", ["scr", "urine_output", "either", "both", "unknown"]),
        ("scr", ["scr", "both"]),
        ("urine_output", ["urine_output", "both"]),
        ("either", ["scr", "urine_output", "either", "both"]),
        ("both", ["both"]),
    ],
)
def test_evidence_filter_mapping_is_explicit(evidence_filter, expected):
    from src.models.data import select_evidence_cohort

    rows = [
        {"patient_id": tag, "aki_evidence": tag}
        for tag in ("scr", "urine_output", "either", "both", "unknown")
    ]
    selected, excluded = select_evidence_cohort(rows, evidence_filter)
    assert [row["aki_evidence"] for row in selected] == expected
    assert excluded == len(rows) - len(expected)


def test_evidence_filter_requires_metadata_and_rejects_bad_values():
    from src.models.data import select_evidence_cohort

    with pytest.raises(ValueError, match="requires aki_evidence"):
        select_evidence_cohort([{"patient_id": "p001"}], "scr")
    with pytest.raises(ValueError, match="Unknown evidence filter"):
        select_evidence_cohort([{"patient_id": "p001", "aki_evidence": "scr"}], "creatinine")
    with pytest.raises(ValueError, match="Invalid AKI evidence"):
        select_evidence_cohort(
            [{"patient_id": "p001", "aki_evidence": "present"}], "all"
        )


def _write_training_matrix(path):
    fields = ["patient_id", "x", "aki_label", "aki_stage", "aki_evidence"]
    rows = []
    for stage, evidence in enumerate(("scr", "scr", "both", "either")):
        for index in range(3):
            rows.append(
                {
                    "patient_id": f"synthetic_{stage}_{index}",
                    "x": str(stage + index / 10),
                    "aki_label": "-1" if stage == 0 else "1",
                    "aki_stage": str(stage),
                    "aki_evidence": evidence,
                }
            )
    rows.extend(
        [
            {"patient_id": "synthetic_unknown_evidence", "x": "0", "aki_label": "-1", "aki_stage": "0", "aki_evidence": "unknown"},
            {"patient_id": "synthetic_unknown_target", "x": "1", "aki_label": "", "aki_stage": "", "aki_evidence": "scr"},
        ]
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_fit_filters_before_split_and_reports_separate_exclusions(tmp_path):
    from src.models.classification import fit

    matrix = tmp_path / "matrix.csv"
    _write_training_matrix(matrix)
    output = tmp_path / "model"
    result = fit(
        matrix,
        output,
        model_type="logistic_regression",
        target_column="aki_label",
        features=["x"],
        evidence_filter="scr",
        epochs=2,
        batch_size=2,
    )

    assert result["training"]["evidence_filter"] == "scr"
    assert result["training"]["excluded_evidence"] is None
    assert result["training"]["excluded_unlabeled"] is None
    split = json.loads((output / "split.json").read_text(encoding="utf-8"))
    assert split["evidence_filter"] == "scr"
    assert split["excluded_evidence"] is None
    assert split["excluded_unlabeled"] is None
    summary = json.loads((output / "cohort_summary.json").read_text(encoding="utf-8"))
    assert summary["aki_label"]["known_label_patients"] is None
    assert summary["aki_label"]["unknown_label_patients"] is None
    selected = set(split["training_patient_ids"] + split["validation_patient_ids"])
    assert all("synthetic_3_" not in pid for pid in selected)
    assert "synthetic_unknown_evidence" not in selected
    assert "synthetic_unknown_target" not in selected
