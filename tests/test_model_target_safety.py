"""Safety boundaries and descriptive coverage for the model orchestration layer."""

import ast
from pathlib import Path

import pytest
from test_model_target_artifacts import KINDS, write_portable_artifact
from test_model_targets import OUTCOME_METADATA, write_outcome_matrix

ROOT = Path(__file__).resolve().parents[1]
OWNED_RUNTIME = (
    "src/models/contracts.py", "src/models/data.py", "src/models/config.py",
    "src/models/classification.py", "src/models/run.py",
    "src/models/rosenblatt_perceptron/run.py", "src/models/rosenblatt_perceptron/training.py",
    "src/models/rosenblatt_perceptron/execution/predict.py", "src/models/evaluation/cohort_summary.py",
    "src/pipeline/registry.py",
)


def test_owned_runtime_functions_have_meaningful_docstrings():
    missing = []
    for relative in OWNED_RUNTIME:
        tree = ast.parse((ROOT / relative).read_text(encoding="utf8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node)
                if not doc or len(doc.split()) < 4:
                    missing.append(f"{relative}:{node.lineno}:{node.name}")
    assert missing == []


@pytest.mark.parametrize("column", OUTCOME_METADATA)
def test_cohort_summary_rejects_outcome_metadata_as_features(column):
    from src.models.evaluation.cohort_summary import summarize_cohort

    with pytest.raises(ValueError, match="predictor"):
        summarize_cohort([{"aki_label": "-1", column: "1"}], [column])


@pytest.mark.parametrize("column", ["postoperative/x"])
def test_cohort_summary_rejects_postoperative_columns_as_features(column):
    from src.models.evaluation.cohort_summary import summarize_cohort

    with pytest.raises(ValueError, match="predictor"):
        summarize_cohort([{"aki_label": "-1", column: "1"}], [column])


@pytest.mark.parametrize("target", ["aki_label", "mortality_label", "favourable_label"])
@pytest.mark.parametrize("invalid", ["0", "2", "-2", "1.0", "true"])
def test_binary_targets_reject_unsigned_or_nonexact_labels(tmp_path, target, invalid):
    from src.models.data import split_rows

    rows = write_outcome_matrix(tmp_path / "matrix.csv")
    rows[0][target] = invalid
    with pytest.raises(ValueError, match="label"):
        split_rows(rows, 0.75, 7, target_column=target)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("existing_output", [False, True])
def test_inference_rejects_unsafe_artifacts_before_any_write(tmp_path, kind, existing_output):
    from src.models.classification import predict_csv

    artifact = tmp_path / "model.json"
    target = "aki_stage" if kind == "multiclass_rosenblatt_perceptron" else "favourable_label"
    write_portable_artifact(artifact, kind, target, "verified_death_minutes")
    novel = tmp_path / "novel.csv"
    novel.write_text("patient_id,verified_death_minutes\nsynthetic_new,3\n", encoding="utf8")
    output = tmp_path / "predictions/output.csv"
    sentinel = b"synthetic existing output\n"
    if existing_output:
        output.parent.mkdir()
        output.write_bytes(sentinel)
    with pytest.raises(ValueError, match="predictor"):
        predict_csv(artifact, novel, output)
    if existing_output:
        assert output.read_bytes() == sentinel
    else:
        assert not output.parent.exists()


def test_numeric_stage_zero_remains_known_in_direct_cohort_summary():
    from src.models.evaluation.cohort_summary import summarize_cohort

    rows = ([{"aki_stage": 0, "x": index} for index in range(5)]
            + [{"aki_stage": 1, "x": index + 5} for index in range(5)])
    summary = summarize_cohort(rows, ["x"])
    assert summary["aki_stage"]["known_label_patients"] is None
    assert [group["label"] for group in summary["aki_stage"]["groups"]] == [0, 1]
