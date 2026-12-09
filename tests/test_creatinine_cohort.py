"""Synthetic paired-creatinine cohort selection, never patient records."""

import csv
from dataclasses import replace

import pytest
from test_operation_input_builder import FIELDS

from src.models.data import read_matrix
from src.preprocessing.inputsModel.builder import build
from src.preprocessing.inputsModel.config import load_config
from src.preprocessing.inputsModel.label_strategy import resolve_labels


def write_observations(path, rows):
    """Write synthetic extracted observations in the real export schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def setup_cohort(root, cases, *, flag="true", source="creatinine"):
    """Build synthetic one-operation patients with independently chosen samples."""
    ini = write_config(root, flag=flag, source=source)
    (root / "config/parameters.ini").write_text(
        "[settings]\n[timestamps]\nfields = time\n"
        "[boundary.operation_start]\nfields = event\nphrases = start\n"
        "[boundary.operation_end]\nfields = event\nphrases = end\n"
        "[parameter.age]\nphase = preoperative\nsource_fields = synthetic.age\n"
        "type = numeric\nunit = months\ntimed = false\n"
        "[parameter.kreatinine]\nphase = preoperative, postoperative\n"
        "source_fields = synthetic.scr\ntype = timeseries\nunit = mg/dL\n",
        encoding="utf-8",
    )
    extracted = root / "results/parameters"
    extracted.mkdir(parents=True)
    (extracted / "operations.csv").write_text(
        "patient_id,operation_id,operation_start_minutes,operation_end_minutes,postoperative_end_minutes\n"
        + "".join(f"{patient},1,0,60,180\n" for patient in cases), encoding="utf-8",
    )
    for patient, samples in cases.items():
        for phase in ("preoperative", "postoperative", "intraoperative"):
            rows = [{"time_minutes": time, "parameter_id": "kreatinine", "value": value,
                     "unit": "mg/dL", "type": "timeseries", "value_origin": "observed",
                     "operation_id": 1 if phase != "preoperative" else ""}
                    for time, value in samples.get(phase, [])]
            if phase == "preoperative":
                rows.append({"time_minutes": "", "parameter_id": "age", "value": 4,
                             "unit": "months", "type": "numeric", "value_origin": "observed"})
            write_observations(extracted / phase / f"{patient}.csv", rows)
    return load_config(ini)


def csv_rows(path):
    """Read only a test-generated CSV and close the handle immediately."""
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_config(root, *, flag="true", source="creatinine"):
    """Write a minimal synthetic input-builder configuration."""
    path = root / "config" / "inputsModel.ini"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"[features]\nparameter_ids = preoperative/age\n"
        f"[labels]\nsource = {source}\nkind = binary\n"
        "[clinical_aki]\ncreatinine_parameter_id = kreatinine\n"
        "creatinine_unit = mg/dL\nbaseline_strategy = preoperative_last\n"
        "threshold_profile = neonatal_2017\n"
        + (f"require_pre_post_creatinine = {flag}\n" if flag is not None else ""),
        encoding="utf-8",
    )
    return path


def test_configuration_enables_paired_creatinine_cohort(tmp_path):
    config = load_config(write_config(tmp_path))
    assert config.label_settings is not None
    assert config.label_settings.clinical.require_pre_post_creatinine is True


def test_creatinine_assessment_defaults_provisional_and_explicit_strict_is_parsed(tmp_path):
    path = write_config(tmp_path)
    config = load_config(path)
    assert config.label_settings is not None
    assert config.label_settings.clinical.assessment == "provisional"

    path.write_text(path.read_text(encoding="utf-8").replace(
        "threshold_profile = neonatal_2017\n",
        "threshold_profile = neonatal_2017\nwindow_hours = 72\n").replace(
        "kind = binary\n", "kind = binary\nassessment = strict\n"), encoding="utf-8")
    strict = load_config(path)
    assert strict.label_settings is not None
    assert strict.label_settings.clinical.assessment == "strict"


def test_provisional_ordinal_config_needs_no_review_evidence_csv(tmp_path):
    path = write_config(tmp_path)
    text = path.read_text(encoding="utf-8").replace(
        "kind = binary\n", "kind = kdigo_stage\nassessment = provisional\n")
    path.write_text(text.replace(
        "threshold_profile = neonatal_2017\n",
        "threshold_profile = neonatal_2017\nwindow_hours = 72\n"), encoding="utf-8")
    config = load_config(path)
    assert config.label_settings is not None
    assert config.label_settings.clinical.assessment == "provisional"
    assert config.label_settings.outcomes.evidence_csv is None


def test_strict_creatinine_assessment_requires_configured_review_evidence(tmp_path):
    path = write_config(tmp_path)
    config = load_config(path)
    assert config.label_settings is not None
    settings = replace(config.label_settings, clinical=replace(
        config.label_settings.clinical, assessment="strict"))
    with pytest.raises(ValueError, match="assessment=strict requires outcomes.evidence_csv"):
        resolve_labels(config.extracted_dir, [], settings)





@pytest.mark.parametrize("flag", [None, "false"])
def test_requirement_is_opt_in(tmp_path, flag):
    config = load_config(write_config(tmp_path, flag=flag))
    assert config.label_settings is not None
    assert config.label_settings.clinical.require_pre_post_creatinine is False


def test_invalid_requirement_boolean_fails(tmp_path):
    with pytest.raises(ValueError):
        load_config(write_config(tmp_path, flag="maybe"))


def test_external_only_source_rejects_creatinine_requirement(tmp_path):
    with pytest.raises(ValueError, match="require_pre_post_creatinine.*creatinine"):
        load_config(write_config(tmp_path, source="external"))


def test_pooled_matrix_excludes_post_only_positive_without_changing_label(tmp_path):
    config = setup_cohort(tmp_path, {
        "paired": {"preoperative": [(-10, 1)], "postoperative": [(90, 1.6)]},
        "post_only": {"postoperative": [(90, 3)]},
    })
    report = build(config)
    rows = csv_rows(config.output_dir / "patients_labeled.csv")
    assert [row["patient_id"] for row in rows] == ["paired"]
    assert report["patients"] == 1
    assert report["cohort_filter"] == {
        "rule": "pre_post_creatinine", "input_rows": 2, "included_rows": 1, "excluded_rows": 1,
    }
    assert not any(key.startswith("postoperative/") for key in rows[0])
    assert rows[0]["creatinine_pre_post_eligible"].casefold() == "true"
    _, features = read_matrix(config.output_dir / "patients_labeled.csv")
    assert features == ["preoperative/age"]
    audit = csv_rows(config.output_dir / "operation_labels.csv")
    assert {row["patient_id"] for row in audit} == {"paired", "post_only"}
    assert next(row for row in audit if row["patient_id"] == "post_only")["aki_label"] == "1"


def test_direct_api_rejects_external_only_requirement_before_file_read(tmp_path):
    config = load_config(write_config(tmp_path))
    assert config.label_settings is not None
    settings = replace(config.label_settings, source="external", csv_path=None)
    with pytest.raises(ValueError, match="require_pre_post_creatinine.*creatinine"):
        resolve_labels(tmp_path, [], settings)


@pytest.mark.parametrize("phase,value,time", [
    ("preoperative", 0, -10), ("preoperative", -1, -10),
    ("preoperative", "nan", -10), ("preoperative", "inf", -10),
    ("preoperative", "invalid", -10), ("preoperative", 1, ""),
    ("preoperative", 1, 0), ("postoperative", 1, ""),
    ("postoperative", 1, 180), ("postoperative", 1, 120.01),
    ("postoperative", 0, 90), ("postoperative", "nan", 90),
])
def test_invalid_or_outside_window_sample_cannot_satisfy_requirement(tmp_path, phase, value, time):
    samples = {"preoperative": [(-10, 1)], "postoperative": [(90, 1)]}
    samples[phase] = [(time, value)]
    config = setup_cohort(tmp_path, {"synthetic": samples})
    assert config.label_settings is not None
    config = replace(config, label_settings=replace(config.label_settings,
        clinical=replace(config.label_settings.clinical, window_hours=1)))
    report = build(config)
    assert csv_rows(config.output_dir / "patients_labeled.csv") == []
    assert report["patients"] == 0
    assert report["cohort_filter"]["excluded_rows"] == 1
    assert report["missing_by_feature"] == {"preoperative/age": 0}


def test_no_creatinine_observations_produces_empty_audited_cohort(tmp_path):
    config = setup_cohort(tmp_path, {"synthetic": {}})
    report = build(config)
    assert report["patients"] == 0
    assert report["cohort_filter"]["excluded_rows"] == 1
    assert len(csv_rows(config.output_dir / "operation_labels.csv")) == 1


@pytest.mark.parametrize("flag,require_labels", [(None, True), ("false", True), ("true", False)])
def test_legacy_or_unlabeled_build_does_not_require_future_creatinine(tmp_path, flag, require_labels):
    config = setup_cohort(tmp_path, {"synthetic": {"postoperative": [(90, 3)]}}, flag=flag)
    report = build(config, require_labels=require_labels)
    name = "patients_labeled.csv" if require_labels else "patients_unlabeled.csv"
    rows = csv_rows(config.output_dir / name)
    assert len(rows) == 1
    assert "cohort_filter" not in report
    if require_labels:
        assert rows[0]["aki_label"] == "1"
    else:
        assert set(rows[0]) == {"patient_id", "preoperative/age"}


def test_intraoperative_reference_is_not_a_preoperative_measurement(tmp_path):
    config = setup_cohort(tmp_path, {"synthetic": {
        "intraoperative": [(20, 1)], "postoperative": [(90, 1.6)]}})
    assert config.label_settings is not None
    config = replace(config, label_settings=replace(config.label_settings,
        clinical=replace(config.label_settings.clinical, include_intraoperative_baseline=True)))
    report = build(config)
    assert report["patients"] == 0


@pytest.mark.parametrize("source", ["external_override", "consensus"])
def test_source_selection_cannot_bypass_availability_requirement(tmp_path, source):
    config = setup_cohort(tmp_path, {
        "paired": {"preoperative": [(-10, 1)], "postoperative": [(90, 3)]},
        "post_only": {"postoperative": [(90, 3)]},
    }, source=source)
    config.labels_csv.parent.mkdir(parents=True)
    config.labels_csv.write_text("patient_id,aki_label\npaired,+1\npost_only,+1\n", encoding="utf-8")
    build(config)
    assert [row["patient_id"] for row in csv_rows(config.output_dir / "patients_labeled.csv")] == ["paired"]


def test_each_mode_filters_and_reports_each_operation_table(tmp_path):
    import shutil

    config = setup_cohort(tmp_path, {
        "paired": {"preoperative": [(-10, 1)], "postoperative": [(90, 1)]},
        "post_only": {"postoperative": [(90, 3)]},
    })
    parameters = config.parameters_ini.read_text(encoding="utf-8").replace(
        "[settings]\n", "[settings]\noperation_mode = independent\npostoperative_mode = each\n")
    config.parameters_ini.write_text(parameters, encoding="utf-8")
    view = config.extracted_dir / "views/operations/operation_001"
    for phase in ("preoperative", "postoperative", "intraoperative"):
        shutil.copytree(config.extracted_dir / phase, view / phase)
    shutil.copyfile(config.extracted_dir / "operations.csv", view / "operations.csv")
    operations = config.extracted_dir / "operations.csv"
    operations.write_text(operations.read_text(encoding="utf-8") + "paired,2,300,360,500\n", encoding="utf-8")
    second = config.extracted_dir / "views/operations/operation_002"
    write_observations(second / "preoperative/paired.csv", [{
        "parameter_id": "age", "value": 4, "type": "numeric", "unit": "months"}])
    (second / "operations.csv").write_text(
        "patient_id,operation_id,operation_start_minutes,operation_end_minutes,postoperative_end_minutes\n"
        "paired,2,300,360,500\n", encoding="utf-8")
    assert config.label_settings is not None
    config = replace(config, label_settings=replace(config.label_settings,
        clinical=replace(config.label_settings.clinical, postoperative_mode="each")))
    report = build(config)
    rows = csv_rows(config.output_dir / "operations/operation_001/patients_labeled.csv")
    assert [row["patient_id"] for row in rows] == ["paired"]
    assert report["operation_tables"]["1"]["cohort_filter"]["excluded_rows"] == 1
    assert report["cohort_filter"] == {
        "rule": "pre_post_creatinine", "input_rows": 3, "included_rows": 1, "excluded_rows": 2,
    }
    assert report["operation_tables"]["2"]["patients"] == 0
    assert report["patients"] == report["unique_patients"] == 1
    assert len(csv_rows(config.output_dir / "operation_labels.csv")) == 3


@pytest.mark.parametrize("mode,first_pre,last_pre,expected", [
    ("last", False, True, 1), ("last", True, False, 0), ("last", True, True, 1),
    ("combined", False, True, 0), ("combined", True, False, 0), ("combined", True, True, 1),
])
def test_repeated_operation_requirement_matches_selected_endpoint(tmp_path, mode, first_pre, last_pre, expected):
    config = setup_cohort(tmp_path, {"synthetic": {
        "preoperative": [(-10, 1)] if first_pre else [],
        "postoperative": [(90, 3)],
    }})
    (config.extracted_dir / "operations.csv").write_text(
        "patient_id,operation_id,operation_start_minutes,operation_end_minutes,postoperative_end_minutes,"
        "preoperative_start_minutes,postoperative_transition_minutes,transition_status\n"
        "synthetic,1,0,60,200,,200,explicit\nsynthetic,2,300,360,500,200,,unverified\n",
        encoding="utf-8",
    )
    pre_path = config.extracted_dir / "preoperative/synthetic.csv"
    pre = csv_rows(pre_path)
    if last_pre:
        pre.append({"time_minutes": 250, "parameter_id": "kreatinine", "value": 1,
                    "unit": "mg/dL", "type": "timeseries", "operation_id": 2})
    write_observations(pre_path, pre)
    post_path = config.extracted_dir / "postoperative/synthetic.csv"
    post = csv_rows(post_path)
    post.append({"time_minutes": 390, "parameter_id": "kreatinine", "value": 3,
                 "unit": "mg/dL", "type": "timeseries", "operation_id": 2})
    write_observations(post_path, post)
    assert config.label_settings is not None
    config = replace(config, label_settings=replace(config.label_settings,
        clinical=replace(config.label_settings.clinical, postoperative_mode=mode)))
    assert build(config)["patients"] == expected


def test_wrong_operation_postoperative_sample_cannot_qualify(tmp_path):
    config = setup_cohort(tmp_path, {"synthetic": {
        "preoperative": [(-10, 1)], "postoperative": [(90, 1)]}})
    path = config.extracted_dir / "postoperative/synthetic.csv"
    rows = csv_rows(path)
    rows[0]["operation_id"] = 2
    write_observations(path, rows)
    assert build(config)["patients"] == 0


@pytest.mark.parametrize("post_time", [60, 120])
def test_operation_end_and_renal_horizon_are_inclusive(tmp_path, post_time):
    config = setup_cohort(tmp_path, {"synthetic": {
        "preoperative": [(-10, 1)], "postoperative": [(post_time, 1)]}})
    assert config.label_settings is not None
    config = replace(config, label_settings=replace(config.label_settings,
        clinical=replace(config.label_settings.clinical, window_hours=1)))
    assert build(config)["patients"] == 1


def test_strict_unknown_target_is_not_confused_with_measurement_absence(tmp_path):
    config = setup_cohort(tmp_path, {"synthetic": {
        "preoperative": [(-10, 1)], "postoperative": [(90, 1)]}})
    assert config.label_settings is not None
    from src.preprocessing.inputsModel.outcomes import EVIDENCE_COLUMNS

    evidence_path = tmp_path / "outcome-evidence.csv"
    with evidence_path.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(EVIDENCE_COLUMNS)
    settings = replace(
        config.label_settings,
        kind="kdigo_stage",
        clinical=replace(config.label_settings.clinical, assessment="strict", window_hours=1),
        outcomes=replace(config.label_settings.outcomes, evidence_csv=evidence_path),
    )
    config = replace(config, label_kind="kdigo_stage", label_settings=settings)
    report = build(config)
    assert report["patients"] == report["unlabeled_patients"] == 1
    assert csv_rows(config.output_dir / "patients_labeled.csv")[0]["aki_label"] == ""


def test_unit_mismatch_fails_before_output_publication(tmp_path):
    config = setup_cohort(tmp_path, {"synthetic": {
        "preoperative": [(-10, 1)], "postoperative": [(90, 1)]}})
    path = config.extracted_dir / "postoperative/synthetic.csv"
    rows = csv_rows(path)
    rows[0]["unit"] = "umol/L"
    write_observations(path, rows)
    with pytest.raises(ValueError, match="unit does not match"):
        build(config)
    assert not config.output_dir.exists()


def make_pipeline_case(root):
    """Prepare a real CLI/XML training probe using only fabricated patients."""
    cases = {f"synthetic_{i:03d}": {"preoperative": [(-10, 1)],
             "postoperative": [(90, 1 if i < 10 else 1.8)]} for i in range(20)}
    cases.update({f"excluded_{i:03d}": {"postoperative": [(90, 3)]} for i in range(10)})
    config = setup_cohort(root, cases)
    for i in range(20):
        path = config.extracted_dir / "preoperative" / f"synthetic_{i:03d}.csv"
        rows = csv_rows(path)
        next(row for row in rows if row["parameter_id"] == "age")["value"] = i + 1
        write_observations(path, rows)
    xml = root / "config/synthetic-pipeline.xml"
    xml.write_text('''<pipelineConfiguration>
  <preprocessing><inputsModel run="true" config="inputsModel.ini" unlabeled="false"/></preprocessing>
  <models><model id="synthetic" type="rosenblatt_perceptron" run="true">
    <inputMatrix>../results/inputsModel/patients_labeled.csv</inputMatrix>
    <outputDir>../results/model</outputDir><targetColumn>aki_label</targetColumn>
    <features><column>preoperative/age</column></features>
    <split trainFraction="0.8" seed="2026"/>
    <options><option name="epochs" value="100"/><option name="clamped" value="true"/></options>
  </model></models>
</pipelineConfiguration>''', encoding="utf-8")
    return xml


def test_cli_xml_applies_cohort_before_real_training_split(tmp_path, monkeypatch):
    import json

    from src.cli import main

    xml = make_pipeline_case(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["pipeline", "--config", str(xml)]) == 0
    report = json.loads((tmp_path / "results/inputsModel/summary.json").read_text())
    assert report["cohort_filter"] == {
        "rule": "pre_post_creatinine", "input_rows": 30, "included_rows": 20, "excluded_rows": 10}
    split = json.loads((tmp_path / "results/model/split.json").read_text())
    train, validation = map(set, (split["training_patient_ids"], split["validation_patient_ids"]))
    assert train.isdisjoint(validation)
    assert train | validation == {f"synthetic_{i:03d}" for i in range(20)}
    artifact = json.loads((tmp_path / "results/model/model.json").read_text())
    assert "postoperative/" not in json.dumps(artifact["transformer"])
