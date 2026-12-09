"""Portable artifact compatibility and leakage tests using numerical fixtures only."""

import json

import pytest
from test_model_targets import OUTCOME_METADATA, TARGET_CLASSES

KINDS = (
    "binary_rosenblatt_perceptron", "multiclass_rosenblatt_perceptron",
    "logistic_regression", "multilayer_perceptron", "multi_output_perceptron",
)


def test_artifact_target_rejects_non_object_payload():
    from src.models.contracts import artifact_target

    with pytest.raises(TypeError, match="Malformed model artifact target"):
        artifact_target([])


def write_portable_artifact(path, kind, target="aki_label", feature="preoperative/x"):
    from src.models.data import Transformer
    from src.models.factory import fit_numeric

    transformer = Transformer.fit([{feature: "-1"}, {feature: "1"}], [feature])
    payload = {
        "schema_version": 1,
        "model_type": kind,
        "target_column": target,
        "transformer": transformer.to_dict(),
    }
    if kind == "binary_rosenblatt_perceptron":
        payload.update(weights=[1.0, 0.0], bias=0.25, threshold=0.0)
    elif kind == "multiclass_rosenblatt_perceptron":
        payload.update(classes=[0, 1, 2, 3], models=[
            {"weights": [1.0, 0.0], "bias": 0.0, "threshold": 0.0} for _ in range(4)
        ])
    else:
        labels = TARGET_CLASSES[target]
        constructor = {"shape": [2, 3, len(labels)]} if kind == "multilayer_perceptron" else {}
        x = [[float(label), 0.0] for label in labels]
        payload["model"] = fit_numeric(kind, x, labels, constructor, {"epochs": 1, "learning_rate": 0.1})
    path.write_text(json.dumps(payload), encoding="utf8")
    return payload


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("column", (*OUTCOME_METADATA, "unphased/recorded_deceased"))
def test_all_artifact_loaders_reject_outcome_metadata(tmp_path, kind, column):
    from src.models.classification import load_artifact
    from src.models.rosenblatt_perceptron.execution.predict import (
        load_artifact as load_rosenblatt,
    )

    target = "aki_stage" if kind == "multiclass_rosenblatt_perceptron" else "aki_label"
    path = tmp_path / "unsafe.json"
    write_portable_artifact(path, kind, target, column)
    loader = load_rosenblatt if "rosenblatt" in kind else load_artifact
    with pytest.raises(ValueError, match="predictor"):
        loader(path)


@pytest.mark.parametrize("kind", [kind for kind in KINDS if kind != "multiclass_rosenblatt_perceptron"])
@pytest.mark.parametrize("corruption", ["unknown_target", "wrong_names", "reversed_direction", "null_semantics"])
def test_artifact_target_semantics_are_validated(tmp_path, kind, corruption):
    from src.models.classification import load_artifact
    from src.models.rosenblatt_perceptron.execution.predict import (
        load_artifact as load_rosenblatt,
    )

    path = tmp_path / "model.json"
    payload = write_portable_artifact(path, kind, "mortality_label")
    payload["target_semantics"] = {
        "labels": {"-1": "No mortality", "1": "Mortality"},
        "positive_label": 1,
        "positive_is_adverse": True,
    }
    if corruption == "unknown_target":
        payload["target_column"] = "unknown_target"
    elif corruption == "wrong_names":
        payload["target_semantics"]["labels"] = {"-1": "Unfavourable", "1": "Favourable"}
    elif corruption == "reversed_direction":
        payload["target_semantics"]["positive_is_adverse"] = False
    else:
        payload["target_semantics"] = None
    path.write_text(json.dumps(payload), encoding="utf8")
    loader = load_rosenblatt if "rosenblatt" in kind else load_artifact
    with pytest.raises(ValueError, match="target|semantic"):
        loader(path)


@pytest.mark.parametrize("target", ["aki_stage", "unknown_target", None])
def test_binary_rosenblatt_rejects_nonbinary_target(tmp_path, target):
    from src.models.rosenblatt_perceptron.execution.predict import load_artifact

    path = tmp_path / "model.json"
    payload = write_portable_artifact(path, "binary_rosenblatt_perceptron")
    payload["target_column"] = target
    path.write_text(json.dumps(payload), encoding="utf8")
    with pytest.raises(ValueError, match="target"):
        load_artifact(path)


def test_targetless_binary_artifact_is_legacy_aki_and_preserves_bias(tmp_path):
    from src.models import contracts
    from src.models.rosenblatt_perceptron.execution.predict import load_artifact

    path = tmp_path / "model.json"
    payload = write_portable_artifact(path, "binary_rosenblatt_perceptron")
    del payload["target_column"]
    path.write_text(json.dumps(payload), encoding="utf8")
    model, _transform = load_artifact(path)
    assert model.bias == 0.25
    assert contracts.artifact_target(payload, legacy_binary=True) == "aki_label"
    payload["labels"] = {"-1": "Unfavourable", "1": "Favourable"}
    path.write_text(json.dumps(payload), encoding="utf8")
    with pytest.raises(ValueError, match="semantic|label"):
        load_artifact(path)
