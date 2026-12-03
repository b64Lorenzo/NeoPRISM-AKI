import pytest

from src.cli import build_parser


@pytest.mark.parametrize(
    "command,kind",
    [("logistic-train", "logistic_regression"), ("mlp-train", "multilayer_perceptron")],
)
def test_new_model_training_commands_share_explicit_target_and_features(command, kind):
    args = build_parser().parse_args(
        [
            command,
            "--input",
            "matrix.csv",
            "--output",
            "trained",
            "--target-column",
            "aki_stage",
            "--features",
            "preoperative/age",
            "--seed",
            "7",
            "--max-epochs",
            "20",
            "--batch-size",
            "5",
            "--evidence-filter",
            "both",
        ]
    )
    assert args.model_type == kind
    assert args.target_column == "aki_stage"
    assert args.features == ["preoperative/age"]
    assert args.max_epochs == 20
    assert args.batch_size == 5
    assert args.seed == 7
    assert args.evidence_filter == "both"


@pytest.mark.parametrize("command", ["logistic-predict", "mlp-predict"])
def test_new_prediction_commands_require_explicit_paths(command):
    args = build_parser().parse_args(
        [
            command,
            "--model",
            "model.json",
            "--input",
            "novel.csv",
            "--output",
            "predicted.csv",
        ]
    )
    assert args.model == "model.json"
    assert args.input == "novel.csv"
    assert args.output == "predicted.csv"


def test_rosenblatt_training_command_exposes_evidence_filter_and_target():
    args = build_parser().parse_args(
        [
            "rosenblatt-train",
            "--evidence-filter",
            "scr",
            "--target-column",
            "aki_stage",
        ]
    )
    assert args.evidence_filter == "scr"
    assert args.target_column == "aki_stage"


def test_evidence_filter_cli_rejects_unknown_value():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["logistic-train", "--evidence-filter", "urine"])
