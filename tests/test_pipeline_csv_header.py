"""Optional CSV inventory stage: synthetic inputs, no clinical INIs."""

import csv
from pathlib import Path

import pytest

from src.cli import main
from src.pipeline.config import load_config
from src.utils import logger


def xml(tmp_path, body):
    path = tmp_path / "pipeline.xml"
    path.write_text(
        "<pipelineConfiguration><preprocessing>"
        + body
        + "</preprocessing></pipelineConfiguration>",
        encoding="utf8",
    )
    return path


def test_csv_header_config_is_optional_typed_and_xml_relative(tmp_path):
    config = load_config(
        xml(
            tmp_path,
            '<csvHeader outputDir="reports"><input>raw</input><field>epic.EVENTS.EVENT</field><field>epic.INGREEP.AN_PROC_NAME</field></csvHeader>',
        )
    )
    assert config.preprocessing is not None
    stage = config.preprocessing.csv_header
    assert stage is not None
    assert stage.inputs == (tmp_path / "raw",)
    assert stage.output_dir == tmp_path / "reports"
    assert stage.fields == ("epic.EVENTS.EVENT", "epic.INGREEP.AN_PROC_NAME")
    assert stage.grouping == "conservative"
    assert stage.run is False
    assert load_config(xml(tmp_path, "")).preprocessing.csv_header is None


def test_pipeline_executes_inventory_before_extraction(tmp_path, monkeypatch):
    import src.preprocessing.parameters.run as extraction

    monkeypatch.setattr(logger, "LOG_FILE", tmp_path / "pipeline.log")
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "ref_13.csv").write_text(
        "epic.EVENTS.EVENT\nadmission start\n", encoding="utf8"
    )
    (raw / "ref_14.csv").write_text(
        "epic.EVENTS.EVENT\nadmission end\n", encoding="utf8"
    )
    config = xml(
        tmp_path,
        '<csvHeader run="true" outputDir="reports"><input>raw</input><field>epic.EVENTS.EVENT</field></csvHeader><extraction run="true" config="not-opened.ini" outputDir="not-used"><input>raw</input></extraction>',
    )

    def checked_extraction(args):
        assert (tmp_path / "reports/field_values.csv").is_file()
        assert args.config == tmp_path / "not-opened.ini"
        return 0

    monkeypatch.setattr(extraction, "run", checked_extraction)
    assert main(["pipeline", "--config", str(config)]) == 0
    with (tmp_path / "reports/header_inventory.csv").open(
        encoding="utf8", newline=""
    ) as stream:
        inventory = list(csv.DictReader(stream))
    assert {row["family"] for row in inventory} == {"ref_13", "ref_14"}
    summary = (tmp_path / "reports/header_summary.md").read_text(encoding="utf8")
    assert (
        "Filename families: 2" in summary and "not a verified patient count" in summary
    )
    log = (tmp_path / "pipeline.log").read_text(encoding="utf8")
    starts = [line for line in log.splitlines() if "|stage_started " in line]
    assert len(starts) == 2
    assert "stage=csv_header" in starts[0] and "stage=extraction" in starts[1]
    assert "admission start" not in log and "ref_13" not in log


def test_disabled_inventory_never_opens_inputs_or_writes_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(logger, "LOG_FILE", tmp_path / "pipeline.log")
    config = xml(
        tmp_path,
        '<csvHeader outputDir="reports"><input>nonexistent</input><field>arbitrary.vendor.FIELD</field></csvHeader>',
    )
    assert main(["pipeline", "--config", str(config)]) == 0
    assert not (tmp_path / "reports").exists()
    assert any(
        "|stage_skipped " in line and "stage=csv_header" in line
        for line in (tmp_path / "pipeline.log").read_text(encoding="utf8").splitlines()
    )


@pytest.mark.parametrize(
    "body,diagnostic",
    [
        ('<csvHeader outputDir="reports"/>', "input"),
        (
            '<csvHeader run="yes" outputDir="reports"><input>x</input></csvHeader>',
            "run",
        ),
        (
            '<csvHeader grouping="guess" outputDir="reports"><input>x</input></csvHeader>',
            "grouping",
        ),
        (
            '<csvHeader outputDir="reports"><input>x</input><field>x</field><field>x</field></csvHeader>',
            "duplicate",
        ),
        (
            '<csvHeader outputDir="reports"><input>x</input><field> </field></csvHeader>',
            "empty",
        ),
    ],
)
def test_inventory_config_rejects_malformed_values(tmp_path, body, diagnostic):
    with pytest.raises(ValueError, match=diagnostic):
        load_config(xml(tmp_path, body))


def test_inventory_example_and_schema_agree(tmp_path):
    etree = pytest.importorskip("lxml.etree")
    root = Path(__file__).resolve().parents[1]
    schema = etree.XMLSchema(etree.parse(str(root / "config/pipeline.xsd")))
    valid = xml(
        tmp_path,
        '<csvHeader run="true" grouping="numbered" outputDir="reports"><input>raw</input><field>epic.EVENTS.EVENT</field></csvHeader>',
    )
    assert schema.validate(etree.parse(str(valid))), str(schema.error_log)
    assert schema.validate(etree.parse(str(root / "config/pipeline.example.xml"))), str(
        schema.error_log
    )
