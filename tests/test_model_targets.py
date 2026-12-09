"""Synthetic contracts for independent recorded-outcome model targets."""

import csv
import json

import pytest

from src.models.contracts import RESEARCH_AUDIT_COLUMNS

TARGET_CLASSES = {
    "aki_label": (-1, 1),
    "mortality_label": (-1, 1),
    "favourable_label": (-1, 1),
    "aki_stage": (0, 1, 2, 3),
    "aki_observed_stage": (0, 1, 2, 3),
}
OUTCOME_METADATA = (
    "B_i", "D_i", "G_i", "aki_label", "mortality_label", "favourable_label",
    "aki_observed_stage", "binary_label", "stage", "status", "reason",
    "aki_stage", "label_status", "label_reason", "aki_label_status",
    "aki_label_reason", "aki_stage_status", "aki_stage_reason", "mortality_status",
    "mortality_reason", "favourable_status", "favourable_reason",
    "mortality_label_status", "mortality_label_reason", "favourable_label_status",
    "favourable_label_reason", "recorded_deceased", "aki_evidence", "mortality_evidence", "favourable_evidence",
    "operation_id", "highest_observed_stage", "operation_count", "assessed_operations",
    "postoperative_mode", "death_time_minutes", "verified_death_minutes",
    "outcome_evidence_provenance", "mortality_window_hours", "label_source",
    "renal_followup_end_minutes", "survival_verified_through_minutes", "termination",
    "provenance", "evidence", "renal_negative_adequate", "renal_maximum_ascertained",
    "assessment", "assessment_provenance", "baseline_scope", "baseline_lookback_hours",
    "baseline_strategy", "baseline_admission_boundary_status",
    "baseline_eligible_preoperation_reading_count",
    "baseline_eligible_previous_postoperative_reading_count", "baseline_eligibility_reason",
    "baseline_coincident_conflict", "baseline_mg_dl", "baseline_reference_mg_dl",
    "baseline_reference_original_value", "baseline_reference_unit",
    "baseline_reference_timestamp_minutes", "baseline_reference_phase",
    "baseline_reference_operation_id", "baseline_reference_source_field",
    "baseline_reference_value_origin", "highest_trigger_reference_mg_dl",
    "highest_trigger_reference_timestamp_minutes", "highest_trigger_reference_phase",
    "highest_trigger_reference_operation_id", "highest_trigger_observation_timestamp_minutes",
    "creatinine_pre_post_eligible", "creatinine_pre_post_eligibility_reason",
    "selected_operation_id", "selected_for_analysis", "selection_policy",
    "selected_outcome_availability", "all_operation_highest_observed_stage",
    "reference_timestamp_minutes", "reference_operation_id", "eligibility_reason",
)
OUTCOME_METADATA = tuple(dict.fromkeys((*OUTCOME_METADATA, *RESEARCH_AUDIT_COLUMNS)))


def write_outcome_matrix(path):
    fields = ["patient_id", "preoperative/x", *OUTCOME_METADATA]
    rows = []
    for index in range(16):
        rows.append({
            **dict.fromkeys(OUTCOME_METADATA, "recorded_evidence"),
            "patient_id": f"synthetic_{index}",
            "preoperative/x": str(index),
            "aki_label": "-1" if index < 8 else "+1",
            "mortality_label": "-1" if index < 8 else "+1",
            "favourable_label": "+1" if index < 8 else "-1",
            "aki_stage": str(index // 4),
            "aki_observed_stage": str(index // 4),
            "binary_label": "-1" if index < 8 else "+1",
            "stage": str(index // 4),
            "status": "determined",
            "reason": "recorded_evidence",
            "aki_evidence": "both",
        })
    rows.append({**rows[0], "patient_id": "renal_unknown", "aki_label": "NA",
                 "aki_stage": "NA", "aki_observed_stage": "NA"})
    rows.append({**rows[-2], "patient_id": "death_unknown", "mortality_label": "NA", "favourable_label": "NA"})
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def test_shared_target_registry_has_signed_binary_semantics():
    from src.models import contracts

    assert contracts.TARGETS == TARGET_CLASSES
    assert contracts.BINARY_TARGETS == frozenset(TARGET_CLASSES) - {
        "aki_stage", "aki_observed_stage"
    }
    for target in TARGET_CLASSES:
        assert contracts.is_binary_target(target) is (
            target not in {"aki_stage", "aki_observed_stage"}
        )
    assert contracts.TARGET_DISPLAY_NAMES["aki_observed_stage"] == (
        "Provisional observed stage 0", "Provisional observed stage 1",
        "Provisional observed stage 2", "Provisional observed stage 3",
    )
    assert contracts.TARGET_DISPLAY_NAMES["mortality_label"] == ("No mortality", "Mortality")
    assert contracts.TARGET_DISPLAY_NAMES["favourable_label"] == ("Unfavourable", "Favourable")


def test_every_exported_target_and_audit_column_is_forbidden_as_a_predictor():
    from src.models.contracts import OUTCOME_COLUMNS, is_forbidden_predictor
    from src.preprocessing.inputsModel.builder import SIDECAR_FIELDS, TARGET_FIELDS

    assert set(RESEARCH_AUDIT_COLUMNS) <= set(TARGET_FIELDS)
    assert set(RESEARCH_AUDIT_COLUMNS) <= set(SIDECAR_FIELDS)
    exported = (set(TARGET_FIELDS) | set(SIDECAR_FIELDS)) - {"patient_id"}
    assert all(is_forbidden_predictor(column) or column in OUTCOME_COLUMNS for column in exported)


def test_sparse_observed_stage_roc_maps_score_columns_to_training_classes(tmp_path):
    from src.models.classification import fit

    matrix = tmp_path / "sparse.csv"
    rows = write_outcome_matrix(matrix)
    for row in rows:
        row["assessment"] = "provisional"
        row["assessment_provenance"] = "creatinine_provisional"
    for index, row in enumerate(rows[:16]):
        row["aki_observed_stage"] = "1" if index < 8 else "3"
    with matrix.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    result = fit(
        matrix, tmp_path / "sparse-model", model_type="logistic_regression",
        target_column="aki_observed_stage", train_fraction=0.75, epochs=2, seed=7,
    )

    assert result["metrics"]["roc"]["undefined_labels"] == [0, 2]
    assert [curve["label"] for curve in result["metrics"]["roc"]["per_class"]] == [1, 3]
    assert result["training"]["target_class_coverage"] == "partial"
    assert result["training"]["missing_target_classes"] == [0, 2]
    assert result["training"]["class_support"]["all_labeled"] == {
        "0": 0, "1": 8, "2": 0, "3": 9,
    }
    expected_assessment = {
        "assessment": ["provisional"],
        "assessment_provenance": ["creatinine_provisional"],
    }
    artifact = json.loads((tmp_path / "sparse-model/model.json").read_text(encoding="utf8"))
    cohort = json.loads((tmp_path / "sparse-model/cohort_summary.json").read_text(encoding="utf8"))
    assert artifact["research_metadata"]["assessment"] == expected_assessment
    assert result["training"]["assessment_metadata"] == expected_assessment
    assert cohort["research_metadata"]["assessment"] == expected_assessment


def test_singleton_observed_stage_class_reports_support_without_loosening_split():
    from src.models.data import split_rows

    rows = [
        {"patient_id": f"synthetic_{index}", "aki_observed_stage": str(label)}
        for index, label in enumerate([0, 1, 1, 2, 2, 3, 3])
    ]
    with pytest.raises(ValueError, match=r"class_counts=\{0: 1, 1: 2, 2: 2, 3: 2\}"):
        split_rows(rows, 0.75, 7, target_column="aki_observed_stage")


@pytest.mark.parametrize("target", TARGET_CLASSES)
def test_automatic_features_omit_every_outcome_but_split_only_selected_unknown(tmp_path, target):
    from src.models.data import read_matrix, split_rows

    path = tmp_path / "matrix.csv"
    write_outcome_matrix(path)
    rows, features = read_matrix(path, target_column=target)
    assert features == ["preoperative/x"]
    training, validation, excluded = split_rows(rows, 0.75, 7, target_column=target)
    assert excluded == 1
    assert len(training) + len(validation) == 17
    ids = {row["patient_id"] for row in training + validation}
    assert ("renal_unknown" in ids) is (
        target not in {"aki_label", "aki_stage", "aki_observed_stage"}
    )
    assert ("death_unknown" in ids) is (target in {"aki_label", "aki_stage", "aki_observed_stage"})


@pytest.mark.parametrize("column", OUTCOME_METADATA)
def test_explicit_feature_selection_rejects_all_outcome_metadata(tmp_path, column):
    from src.models.data import read_matrix

    path = tmp_path / "matrix.csv"
    write_outcome_matrix(path)
    with pytest.raises(ValueError, match="predictor"):
        read_matrix(path, features=[column])


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize(
    "column", ["postoperative/x", "postoperative/recorded_deceased"]
)
def test_postoperative_columns_are_rejected_not_silently_admitted(
    tmp_path, explicit, column
):
    from src.models.data import read_matrix

    path = tmp_path / "matrix.csv"
    path.write_text(
        f"patient_id,preoperative/x,{column},aki_label\na,1,2,-1\n",
        encoding="utf8",
    )
    with pytest.raises(ValueError, match="predictor"):
        read_matrix(path, features=[column] if explicit else None)


@pytest.mark.parametrize("model_type", [
    "rosenblatt_perceptron", "logistic_regression", "multilayer_perceptron", "multi_output_perceptron",
])
@pytest.mark.parametrize("target", TARGET_CLASSES)
def test_every_model_fits_roundtrips_and_reports_each_target(tmp_path, model_type, target):
    import os

    from src.models.classification import fit, load_artifact, predict_csv
    from src.models.rosenblatt_perceptron.execution.predict import (
        load_artifact as load_rosenblatt,
    )

    matrix = tmp_path / "matrix.csv"
    rows = write_outcome_matrix(matrix)
    output = tmp_path / "trained"
    result = fit(matrix, output, model_type=model_type, target_column=target, epochs=2, seed=7)
    artifact = json.loads((output / "model.json").read_text(encoding="utf8"))
    split = json.loads((output / "split.json").read_text(encoding="utf8"))
    assert artifact["target_column"] == target
    assert artifact["target_semantics"]["labels"] == dict(zip(map(str, TARGET_CLASSES[target]), {
        "aki_label": ("No AKI", "AKI"),
        "mortality_label": ("No mortality", "Mortality"),
        "favourable_label": ("Unfavourable", "Favourable"),
        "aki_stage": ("Stage 0", "Stage 1", "Stage 2", "Stage 3"),
        "aki_observed_stage": (
            "Provisional observed stage 0", "Provisional observed stage 1",
            "Provisional observed stage 2", "Provisional observed stage 3",
        ),
    }[target]))
    if target not in {"aki_stage", "aki_observed_stage"}:
        assert artifact["target_semantics"]["positive_label"] == 1
        assert artifact["target_semantics"]["positive_is_adverse"] is (target != "favourable_label")
    assert artifact["transformer"]["features"] == ["preoperative/x"]
    assert result["training"]["excluded_unlabeled"] == 1
    assert result["metrics"]["labels"] == list(TARGET_CLASSES[target])
    assert result["metrics"]["roc"]["average"] == (
        "macro_ovr" if target in {"aki_stage", "aki_observed_stage"} else "binary"
    )
    assert len(split["training_patient_ids"]) + len(split["validation_patient_ids"]) == 17
    assert result["training"]["training_patients"] == len(split["training_patient_ids"])
    assert result["training"]["validation_patients"] == len(split["validation_patient_ids"])
    if model_type == "rosenblatt_perceptron":
        _model, _transformer = load_rosenblatt(output / "model.json")
        assert artifact["model_type"] == (
            "multiclass_rosenblatt_perceptron"
            if target in {"aki_stage", "aki_observed_stage"}
            else "binary_rosenblatt_perceptron"
        )
    else:
        _model, _transformer, loaded_target = load_artifact(output / "model.json")
        assert loaded_target == target
        execution = result["training"]["execution"]
        assert execution["backend"] == "ray"
        assert execution["worker_pid"] != os.getpid()
    summary = json.loads((output / "cohort_summary.json").read_text(encoding="utf8"))
    known_rows = [row for row in rows if row[target] not in {"", "NA", None}]
    label_counts = {
        label: sum(1 for row in known_rows if int(row[target]) == label)
        for label in TARGET_CLASSES[target]
    }
    expected_support = {str(label): count for label, count in label_counts.items()}
    assert result["training"]["class_support"]["all_labeled"] == expected_support
    assert split["class_support"]["all_labeled"] == expected_support
    assert result["training"]["target_class_coverage"] == "complete"
    assert result["training"]["missing_target_classes"] == []
    assert summary[target]["known_label_patients"] == len(known_rows)
    assert summary[target]["unknown_label_patients"] == len(rows) - len(known_rows)
    labels = artifact["target_semantics"]["labels"]
    expected_groups = [
        labels[str(label)]
        for label in TARGET_CLASSES[target]
        if label_counts[label] > 0
    ]
    assert [group["name"] for group in summary[target]["groups"]] == expected_groups
    assert {group["label"]: group["patients"] for group in summary[target]["groups"]} == {
        label: count for label, count in label_counts.items() if count > 0
    }
    assert all(set(group["features"]) == {"preoperative/x"} for group in summary[target]["groups"])
    with (output / "validation/confusion_matrix.csv").open(newline="", encoding="utf8") as stream:
        assert next(csv.reader(stream))[1:] == list(artifact["target_semantics"]["labels"].values())
    novel = tmp_path / "novel.csv"
    novel.write_text("patient_id,preoperative/x\nnew_synthetic,3\n", encoding="utf8")
    assert predict_csv(output / "model.json", novel, tmp_path / "predictions.csv", expected_type=model_type) == 1
    with (tmp_path / "predictions.csv").open(newline="", encoding="utf8") as stream:
        predictions = list(csv.DictReader(stream))
    assert len(predictions) == 1
    assert int(predictions[0]["predicted_label"]) in TARGET_CLASSES[target]
    assert not set(TARGET_CLASSES) & set(predictions[0])


@pytest.mark.parametrize("target", TARGET_CLASSES)
def test_legacy_reader_and_entrypoint_use_shared_target_contract(tmp_path, target):
    from src.models.rosenblatt_perceptron.training import fit, read_matrix, split

    matrix = tmp_path / "matrix.csv"
    write_outcome_matrix(matrix)
    rows, features = read_matrix(matrix, target_column=target)
    assert features == ["preoperative/x"]
    training, validation, excluded = split(rows, 0.75, 7, target_column=target)
    assert excluded == 1
    assert len(training) + len(validation) == 17
    result = fit(matrix, tmp_path / "legacy", target_column=target, features=features, epochs=2)
    artifact = json.loads((tmp_path / "legacy/model.json").read_text(encoding="utf8"))
    assert artifact["target_column"] == target
    assert result["metrics"]["labels"] == list(TARGET_CLASSES[target])
