import pytest
from test_operation_input_builder import setup_builder
from test_operation_labels import write_operations, write_readings

from src.preprocessing.inputsModel.clinical_labels import ClinicalLabelConfig
from src.preprocessing.inputsModel.config import load_config
from src.preprocessing.inputsModel.label_strategy import LabelSettings, resolve_labels


@pytest.mark.parametrize("post_value, expected", [(1.6, 1), (1.0, -1)])
def test_creatinine_binary_uses_available_samples_without_review_or_window(
    tmp_path, post_value, expected
):
    write_operations(tmp_path, [[1, 0, 60, ""]])
    write_readings(tmp_path, "preoperative", [(-60, 1.0)])
    write_readings(tmp_path, "postoperative", [(90, post_value)])
    options = ClinicalLabelConfig(
        creatinine_parameter_id="kreatinine",
        creatinine_unit="mg/dL",
        baseline_strategy="preoperative_last",
        window_hours=None,
        threshold_profile="neonatal_2017",
    )

    result = resolve_labels(
        tmp_path,
        ["p1"],
        LabelSettings(source="creatinine", kind="binary", clinical=options),
    )["p1"]

    assert result["B_i"] == int(expected == 1)
    assert result["binary_label"] == expected
    assert result["status"] == "determined"
    assert result["reason"] == "provisional_creatinine_only"
    assert result["operations"][1]["termination"] == "unknown"


def test_binary_creatinine_configuration_allows_missing_window(tmp_path):
    setup_builder(tmp_path)
    path = tmp_path / "config/inputsModel.ini"
    text = path.read_text(encoding="utf8").replace(
        "kind = kdigo_stage", "kind = binary"
    ).replace("column = aki_stage", "column = aki_label").replace(
        "source = external", "source = creatinine"
    )
    path.write_text(
        text
        + "\n[clinical_aki]\n"
        + "creatinine_parameter_id = kreatinine\n"
        + "creatinine_unit = mg/dL\n"
        + "baseline_strategy = preoperative_last\n"
        + "threshold_profile = neonatal_2017\n",
        encoding="utf8",
    )

    config = load_config(path)

    assert config.label_settings.kind == "binary"
    assert config.label_settings.clinical.window_hours is None


def test_stage_derivation_still_requires_a_defined_window(tmp_path):
    setup_builder(tmp_path)
    path = tmp_path / "config/inputsModel.ini"
    text = path.read_text(encoding="utf8").replace(
        "source = external", "source = creatinine"
    )
    path.write_text(
        text
        + "\n[clinical_aki]\n"
        + "creatinine_parameter_id = kreatinine\n"
        + "creatinine_unit = mg/dL\n"
        + "baseline_strategy = preoperative_last\n"
        + "threshold_profile = neonatal_2017\n",
        encoding="utf8",
    )

    with pytest.raises(ValueError, match="window_hours"):
        load_config(path)


def test_binary_renal_label_excludes_postmortem_measurements():
    from src.preprocessing.inputsModel.clinical_labels import _assess_operation
    from src.preprocessing.inputsModel.outcomes import EpisodeEvidence
    from src.preprocessing.operation_metadata import OperationWindow

    options = ClinicalLabelConfig(
        creatinine_parameter_id="kreatinine",
        creatinine_unit="mg/dL",
        baseline_strategy="preoperative_last",
        window_hours=None,
        threshold_profile="neonatal_2017",
    )
    window = OperationWindow(operation_id=1, start=0, end=60, postoperative_end=None)
    evidence = EpisodeEvidence(
        termination="live",
        verified_death_minutes=100,
        provenance="synthetic reviewed evidence",
    )
    phases = {
        "preoperative": [(-60, 1.0, None)],
        "intraoperative": [],
        "postoperative": [(90, 1.0, None), (110, 1.6, None)],
    }

    result = _assess_operation(window, phases, options, evidence, simple_binary=True)

    assert result["binary_label"] == -1
    assert result["highest_observed_stage"] == 0
    assert result["postoperative_samples"] == 1


def test_provisional_binary_respects_reviewed_renal_followup_end():
    from src.preprocessing.inputsModel.clinical_labels import _assess_operation
    from src.preprocessing.inputsModel.outcomes import EpisodeEvidence
    from src.preprocessing.operation_metadata import OperationWindow

    options = ClinicalLabelConfig(
        creatinine_parameter_id="kreatinine",
        creatinine_unit="mg/dL",
        baseline_strategy="preoperative_last",
        window_hours=None,
        threshold_profile="neonatal_2017",
    )
    window = OperationWindow(operation_id=1, start=0, end=60, postoperative_end=None)
    evidence = EpisodeEvidence(
        termination="live",
        renal_followup_end_minutes=120,
        provenance="synthetic reviewed follow-up",
    )
    phases = {
        "preoperative": [(-60, 1.0, None)],
        "intraoperative": [],
        "postoperative": [(90, 1.0, None), (150, 1.6, None)],
    }

    result = _assess_operation(window, phases, options, evidence, simple_binary=True)

    assert result["binary_label"] == -1
    assert result["highest_observed_stage"] == 0
    assert result["postoperative_samples"] == 1


@pytest.mark.parametrize("post_time", [60, 10_000])
def test_provisional_binary_uses_available_sample_at_operation_end_or_later(
    tmp_path, post_time
):
    write_operations(tmp_path, [[1, 0, 60, ""]])
    write_readings(tmp_path, "preoperative", [(-60, 1.0)])
    write_readings(tmp_path, "postoperative", [(post_time, 1.6)])
    options = ClinicalLabelConfig(
        creatinine_parameter_id="kreatinine",
        creatinine_unit="mg/dL",
        baseline_strategy="preoperative_last",
        window_hours=None,
        threshold_profile="neonatal_2017",
    )

    result = resolve_labels(
        tmp_path,
        ["p1"],
        LabelSettings(source="creatinine", kind="binary", clinical=options),
    )["p1"]["operations"][1]

    assert result["binary_label"] == 1
    assert result["postoperative_samples"] == 1
    assert result["reason"] == "provisional_creatinine_only"


def test_provisional_binary_excludes_sample_at_exclusive_next_operation_boundary(tmp_path):
    write_operations(tmp_path, [[1, 0, 60, ""], [2, 100, 160, ""]])
    write_readings(tmp_path, "preoperative", [(-60, 1.0)])
    write_readings(tmp_path, "postoperative", [(90, 1.0), (100, 1.6), (161, 1.0)])
    options = ClinicalLabelConfig(
        creatinine_parameter_id="kreatinine",
        creatinine_unit="mg/dL",
        baseline_strategy="preoperative_last",
        window_hours=None,
        threshold_profile="neonatal_2017",
    )

    result = resolve_labels(
        tmp_path,
        ["p1"],
        LabelSettings(source="creatinine", kind="binary", clinical=options),
    )["p1"]["operations"][1]

    assert result["binary_label"] == -1
    assert result["postoperative_samples"] == 1
    assert result["reason"] == "provisional_creatinine_only"
