"""Synthetic CLI/XML target routing with real training and Ray-free inference."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_model_cli_smoke import _run
from test_model_target_artifacts import KINDS, write_portable_artifact
from test_model_targets import OUTCOME_METADATA, TARGET_CLASSES, write_outcome_matrix

ROOT = Path(__file__).resolve().parents[1]
PREFIXES = {"rosenblatt": "rosenblatt_perceptron", "logistic": "logistic_regression", "mlp": "multilayer_perceptron", "multioutput": "multi_output_perceptron"}


def write_pipeline(path, model_type, target, feature="preoperative/x", *, enabled=True, configured=False):
    options = '<option name="config" value="models.ini"/>' if configured else '<option name="epochs" value="2"/>'
    path.write_text(f'''<pipelineConfiguration><models>
<model id="synthetic" type="{model_type}" run="{str(enabled).lower()}">
<inputMatrix>matrix.csv</inputMatrix><outputDir>xml</outputDir>
<targetColumn>{target}</targetColumn><features><column>{feature}</column></features>
<split trainFraction="0.8" seed="7"/><options>{options}</options>
</model></models></pipelineConfiguration>''', encoding="utf8")
    return path


@pytest.mark.parametrize("prefix", PREFIXES)
@pytest.mark.parametrize("target", TARGET_CLASSES)
def test_cli_parser_uses_shared_target_registry_and_explicit_features(prefix, target):
    from src.cli import build_parser

    args = build_parser().parse_args([f"{prefix}-train", "--target-column", target, "--features", "preoperative/x"])
    assert args.target_column == target
    assert args.features == ["preoperative/x"]


@pytest.mark.parametrize("model_type", PREFIXES.values())
@pytest.mark.parametrize("target", TARGET_CLASSES)
def test_xml_registry_prepares_every_model_target(tmp_path, model_type, target):
    from src.pipeline.config import load_config

    path = write_pipeline(tmp_path / "pipeline.xml", model_type, target, enabled=False)
    step = load_config(path).models[0]
    assert step.config.target_column == target
    assert step.options["epochs"] == 2


@pytest.mark.parametrize("model_type", [kind for kind in PREFIXES.values() if kind != "rosenblatt_perceptron"])
@pytest.mark.parametrize("target", ["mortality_label", "favourable_label"])
def test_xml_ini_registry_uses_shared_targets_without_opening_disabled_profiles(tmp_path, model_type, target):
    from src.pipeline.config import load_config

    path = write_pipeline(tmp_path / "pipeline.xml", model_type, target, enabled=False, configured=True)
    step = load_config(path).models[0]
    assert step.config.target_column == target
    assert step.options["model_config"] == (tmp_path / "models.ini").resolve()
    assert not (tmp_path / "models.ini").exists()


@pytest.mark.parametrize("model_type", PREFIXES.values())
@pytest.mark.parametrize("column", OUTCOME_METADATA)
def test_xml_registry_rejects_all_explicit_outcome_metadata(tmp_path, model_type, column):
    from src.pipeline.config import load_config

    path = write_pipeline(tmp_path / "pipeline.xml", model_type, "aki_label", column, enabled=False)
    with pytest.raises(ValueError, match="predictor|feature"):
        load_config(path)


@pytest.mark.parametrize("prefix,target", [(prefix, target) for prefix in PREFIXES for target in ("mortality_label", "favourable_label")])
def test_actual_cli_and_xml_train_and_predict_new_targets(tmp_path, prefix, target):
    matrix = tmp_path / "matrix.csv"
    write_outcome_matrix(matrix)
    cli_output = tmp_path / "cli"
    _run(f"{prefix}-train", "--input", matrix, "--output", cli_output, "--target-column", target, "--features", "preoperative/x", "--max-epochs", "2", "--seed", "7")
    path = write_pipeline(tmp_path / "pipeline.xml", PREFIXES[prefix], target)
    _run("pipeline", "--config", path)
    cli = json.loads((cli_output / "model.json").read_text(encoding="utf8"))
    xml = json.loads((tmp_path / "xml/model.json").read_text(encoding="utf8"))
    assert cli["target_column"] == xml["target_column"] == target
    assert cli["target_semantics"] == xml["target_semantics"]
    assert cli["transformer"] == xml["transformer"]
    assert cli["training"]["excluded_unlabeled"] == 1
    assert xml["training"]["excluded_unlabeled"] == 1
    assert cli["model_type"] == xml["model_type"]
    if prefix == "rosenblatt":
        assert cli["weights"] == xml["weights"]
        assert cli["model_type"] == "binary_rosenblatt_perceptron"
    else:
        assert cli["model"] == xml["model"]
        assert cli["training"]["execution"]["backend"] == xml["training"]["execution"]["backend"] == "ray"
    novel = tmp_path / "novel.csv"
    novel.write_text("patient_id,preoperative/x\nnew_synthetic,3\n", encoding="utf8")
    _run(f"{prefix}-predict", "--model", cli_output / "model.json", "--input", novel, "--output", tmp_path / "prediction.csv")
    with (tmp_path / "prediction.csv").open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert int(rows[0]["predicted_label"]) in (-1, 1)
    assert not {"true_label", *TARGET_CLASSES} & rows[0].keys()
    metrics = json.loads((cli_output / "validation/metrics.json").read_text(encoding="utf8"))
    assert metrics["target_column"] == target
    assert not any("aki" in key for key in metrics)


@pytest.mark.parametrize("prefix", PREFIXES)
def test_actual_cli_and_xml_train_and_predict_observed_stage(tmp_path, prefix):
    target = "aki_observed_stage"
    matrix = tmp_path / "matrix.csv"
    write_outcome_matrix(matrix)
    cli_output = tmp_path / "cli"
    _run(
        f"{prefix}-train", "--input", matrix, "--output", cli_output,
        "--target-column", target, "--features", "preoperative/x",
        "--max-epochs", "2", "--seed", "7",
    )
    path = write_pipeline(tmp_path / "pipeline.xml", PREFIXES[prefix], target)
    _run("pipeline", "--config", path)
    cli_artifact = json.loads((cli_output / "model.json").read_text(encoding="utf8"))
    xml_artifact = json.loads((tmp_path / "xml/model.json").read_text(encoding="utf8"))
    assert cli_artifact["target_column"] == xml_artifact["target_column"] == target
    assert cli_artifact["target_semantics"] == xml_artifact["target_semantics"]
    assert cli_artifact["transformer"]["features"] == xml_artifact["transformer"]["features"] == [
        "preoperative/x"
    ]
    assert cli_artifact["training"]["target_class_coverage"] == "complete"
    assert set(map(int, cli_artifact["training"]["class_support"]["validation"])) == {0, 1, 2, 3}
    novel = tmp_path / "novel.csv"
    novel.write_text("patient_id,preoperative/x\nnew_synthetic,3\n", encoding="utf8")
    destination = tmp_path / "prediction.csv"
    _run(
        f"{prefix}-predict", "--model", cli_output / "model.json", "--input", novel,
        "--output", destination,
    )
    with destination.open(newline="", encoding="utf8") as stream:
        predictions = list(csv.DictReader(stream))
    assert len(predictions) == 1
    assert predictions[0]["patient_id"] == "new_synthetic"
    assert int(predictions[0]["predicted_label"]) in (0, 1, 2, 3)
    assert not {"true_label", *TARGET_CLASSES} & predictions[0].keys()
    assert json.loads((cli_output / "validation/metrics.json").read_text(encoding="utf8"))["roc"][
        "undefined_labels"
    ] == []


@pytest.mark.parametrize("kind", KINDS)
def test_artifact_inference_in_fresh_process_never_imports_ray(tmp_path, kind):
    target = "aki_stage" if kind == "multiclass_rosenblatt_perceptron" else "favourable_label"
    artifact = tmp_path / "model.json"
    write_portable_artifact(artifact, kind, target)
    novel = tmp_path / "novel.csv"
    novel.write_text("patient_id,preoperative/x\nnew_synthetic,3\n", encoding="utf8")
    output = tmp_path / "prediction.csv"
    code = '''import builtins,sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == "ray" or name.startswith("ray."):
        raise AssertionError("Inference imported Ray")
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from src.models.classification import predict_csv
assert predict_csv(*sys.argv[1:]) == 1
assert not any(name == "ray" or name.startswith("ray.") for name in sys.modules)
print("ray_free_inference_verified")
'''
    result = subprocess.run(
        [sys.executable, "-c", code, str(artifact), str(novel), str(output)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        cwd=ROOT,
        env=os.environ.copy(),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ray_free_inference_verified" in result.stdout
    assert output.exists()
