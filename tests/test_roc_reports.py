import json

import pytest


def test_binary_report_writes_score_based_roc_and_auc(tmp_path):
    from src.models.evaluation.report import save_classification_report

    result = save_classification_report(
        tmp_path,
        [-1] * 10 + [1] * 10,
        [-1] * 5 + [1] * 5 + [-1] * 5 + [1] * 5,
        labels=[-1, 1],
        scores=[-2.0] * 5 + [0.5] * 5 + [-0.5] * 5 + [2.0] * 5,
        score_kind="decision_score",
    )

    assert result["confusion_matrix"] == [[5, 5], [5, 5]]
    assert result["roc_auc"] == 0.75
    assert "privacy_suppressed" not in result
    assert result["roc"]["score_kind"] == "decision_score"
    assert result["roc"]["macro_auc"] == 0.75
    assert (tmp_path / "roc_curve.html").is_file()
    assert "uncalibrated decision scores" in (tmp_path / "roc_curve.html").read_text().lower()
    assert json.loads((tmp_path / "metrics.json").read_text()) == result


def test_multiclass_report_writes_one_vs_rest_curves_and_macro_auc(tmp_path):
    from src.models.evaluation.report import save_classification_report

    truth = [0, 0, 1, 1, 2, 2]
    scores = [
        [0.8, 0.1, 0.1],
        [0.6, 0.2, 0.2],
        [0.2, 0.7, 0.1],
        [0.1, 0.6, 0.3],
        [0.1, 0.2, 0.7],
        [0.2, 0.2, 0.6],
    ]
    result = save_classification_report(
        tmp_path,
        truth,
        truth,
        labels=[0, 1, 2, 3],
        scores=scores,
        score_labels=[0, 1, 2],
        score_kind="probability",
    )

    assert "privacy_suppressed" not in result
    assert result["confusion_matrix"] == [
        [2, 0, 0, 0],
        [0, 2, 0, 0],
        [0, 0, 2, 0],
        [0, 0, 0, 0],
    ]
    assert result["roc"]["average"] == "macro_ovr"
    assert "suppressed" not in result["roc"]
    assert result["roc"]["per_class"]
    html = (tmp_path / "roc_curve.html").read_text().lower()
    assert "stage 0" in html and "stage 1" in html


def test_report_rejects_misaligned_or_nonfinite_scores(tmp_path):
    from src.models.evaluation.report import save_classification_report

    with pytest.raises(ValueError, match="score"):
        save_classification_report(
            tmp_path / "short", [-1, 1], [-1, 1], labels=[-1, 1], scores=[0.1]
        )
    with pytest.raises(ValueError, match="finite"):
        save_classification_report(
            tmp_path / "nonfinite",
            [-1, 1],
            [-1, 1],
            labels=[-1, 1],
            scores=[0.0, float("nan")],
        )


@pytest.mark.parametrize("existing_output", [False, True], ids=["new", "existing"])
@pytest.mark.parametrize(
    "score_labels,diagnostic",
    [
        (None, "explicit score_labels"),
        ([0, 1], "observed truth"),
        ([3, 0], "observed truth"),
    ],
)
def test_report_rejects_incomplete_score_mapping_before_output_writes(
    tmp_path, existing_output, score_labels, diagnostic
):
    from src.models.evaluation.report import save_classification_report

    output = tmp_path / "report"
    sentinel = b"synthetic existing metrics\n"
    if existing_output:
        output.mkdir()
        (output / "metrics.json").write_bytes(sentinel)

    with pytest.raises(ValueError, match=diagnostic):
        save_classification_report(
            output,
            [1, 1, 3, 3],
            [1, 1, 3, 3],
            labels=[0, 1, 2, 3],
            scores=[[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]],
            score_labels=score_labels,
            score_kind="probability",
        )

    if existing_output:
        assert sorted(path.name for path in output.iterdir()) == ["metrics.json"]
        assert (output / "metrics.json").read_bytes() == sentinel
    else:
        assert not output.exists()


@pytest.mark.parametrize("score_labels", [[1, 3], [3, 1], None])
def test_sparse_stage_report_preserves_declared_score_order(tmp_path, score_labels):
    from src.models.evaluation.report import save_classification_report

    columns = {
        0: [0.0, 0.0, 0.0, 0.0],
        1: [0.9, 0.8, 0.2, 0.1],
        2: [0.0, 0.0, 0.0, 0.0],
        3: [0.1, 0.2, 0.8, 0.9],
    }
    order = [0, 1, 2, 3] if score_labels is None else score_labels
    scores = list(zip(*(columns[label] for label in order)))
    report = save_classification_report(
        tmp_path,
        [1, 1, 3, 3],
        [1, 1, 3, 3],
        labels=[0, 1, 2, 3],
        scores=scores,
        score_labels=score_labels,
        score_kind="probability",
    )

    assert "privacy_suppressed" not in report
    assert report["confusion_matrix"] == [
        [0, 0, 0, 0],
        [0, 2, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 2],
    ]
    assert report["roc"]["average"] == "macro_ovr"
    assert "suppressed" not in report["roc"]
    assert json.loads((tmp_path / "metrics.json").read_text()) == report


@pytest.mark.parametrize(
    "labels,scores",
    [
        ([-1, 1], [-0.5, 0.8]),
        ([0, 1, 2], [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]),
    ],
    ids=["binary", "multiclass"],
)
@pytest.mark.parametrize("with_scores", [False, True], ids=["no-scores", "scores"])
def test_report_reuses_single_pass_truth_for_metrics_and_roc(
    tmp_path, labels, scores, with_scores
):
    from src.models.evaluation.report import save_classification_report

    report = save_classification_report(
        tmp_path,
        iter(labels),
        iter(labels),
        labels=iter(labels),
        scores=iter(scores) if with_scores else None,
    )

    assert report["labels"] == labels
    assert "privacy_suppressed" not in report
    assert report["confusion_matrix"] == [
        [int(actual == predicted) for predicted in labels]
        for actual in labels
    ]
    assert report["accuracy"] == 1.0
    if with_scores:
        assert "suppressed" not in report["roc"]
        assert (tmp_path / "roc_curve.html").is_file()
        assert "suppressed" not in (tmp_path / "roc_curve.html").read_text().lower()
    else:
        assert "roc" not in report
        assert not (tmp_path / "roc_curve.html").exists()
    assert (tmp_path / "confusion_matrix.csv").is_file()
    assert (tmp_path / "confusion_matrix.html").is_file()
    assert json.loads((tmp_path / "metrics.json").read_text()) == report
