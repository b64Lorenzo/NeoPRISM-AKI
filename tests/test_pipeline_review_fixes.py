"""Independent-review regressions: synthetic inputs, identity, exact names and logs."""

import csv

import pytest

from src.cli import main
from src.preprocessing.csv_header.fields import write_field_reports
from src.preprocessing.csv_header.inventory import write_csv_header_descriptions
from src.utils import logger


@pytest.mark.parametrize("entry", ["fields", "headers", "cli"])
def test_explicit_input_under_report_root_is_never_silently_overwritten(
    tmp_path, monkeypatch, entry
):
    monkeypatch.setattr(logger, "LOG_FILE", tmp_path / "pipeline.log")
    outside = tmp_path / "outside.csv"
    outside.write_text("chosen\noutside\n", encoding="utf8")
    output = tmp_path / "out"
    output.mkdir()
    supplied = output / (
        "header_inventory.csv" if entry == "headers" else "field_values.csv"
    )
    supplied.write_text("chosen\nexplicit synthetic input\n", encoding="utf8")
    original = supplied.read_bytes()
    if entry == "cli":
        assert (
            main(
                [
                    "csv-header",
                    "--input",
                    str(outside),
                    str(supplied),
                    "--output-dir",
                    str(output),
                    "--field",
                    "chosen",
                ]
            )
            == 2
        )
    else:
        with pytest.raises(ValueError, match="input|output|overlap"):
            if entry == "fields":
                write_field_reports([outside, supplied], output, ["chosen"])
            else:
                write_csv_header_descriptions(
                    [outside, supplied],
                    output,
                    output / "header_inventory.csv",
                    output / "header_summary.md",
                )
    assert supplied.read_bytes() == original
    assert not (output / "field_observations.csv").exists()


def make_xml(tmp_path, fields):
    path = tmp_path / "pipeline.xml"
    path.write_text(
        '<pipelineConfiguration><preprocessing><csvHeader run="true" outputDir="reports"><input>ref_raw.csv</input>'
        + fields
        + "</csvHeader></preprocessing></pipelineConfiguration>",
        encoding="utf8",
    )
    return path


def test_xml_selected_field_whitespace_is_literal(tmp_path, monkeypatch):
    from src.pipeline.config import load_config

    monkeypatch.setattr(logger, "LOG_FILE", tmp_path / "pipeline.log")
    (tmp_path / "ref_raw.csv").write_text(
        "chosen, chosen \nwrong-column,right-column\n", encoding="utf8"
    )
    path = make_xml(tmp_path, "<field> chosen </field>")
    parsed = load_config(path)
    assert parsed.preprocessing.csv_header.fields == (" chosen ",)
    assert main(["pipeline", "--config", str(path)]) == 0
    with (tmp_path / "reports/field_values.csv").open(
        encoding="utf8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["source_field"], row["value"]) for row in rows] == [
        (" chosen ", "right-column")
    ]


def test_spaced_and_unspaced_xml_fields_are_distinct_in_parser_and_schema(tmp_path):
    from pathlib import Path

    from src.pipeline.config import load_config

    path = make_xml(tmp_path, "<field>chosen</field><field> chosen </field>")
    assert load_config(path).preprocessing.csv_header.fields == ("chosen", " chosen ")
    etree = pytest.importorskip("lxml.etree")
    root = Path(__file__).resolve().parents[1]
    schema = etree.XMLSchema(etree.parse(str(root / "config/pipeline.xsd")))
    assert schema.validate(etree.parse(str(path))), str(schema.error_log)


@pytest.mark.parametrize("entry", ["parameters-extraction", "pipeline"])
def test_ini_parser_errors_have_a_terminal_command_failure(
    tmp_path, monkeypatch, entry
):
    sink = tmp_path / "pipeline.log"
    monkeypatch.setattr(logger, "LOG_FILE", sink)
    bad_ini = tmp_path / "private-synthetic-config.ini"
    bad_ini.write_text("[settings]\n[settings]\n", encoding="utf8")
    source = tmp_path / "ref_raw.csv"
    source.write_text("reading\n1\n", encoding="utf8")
    if entry == "parameters-extraction":
        argv = [
            entry,
            "--config",
            str(bad_ini),
            "--input",
            str(source),
            "--output-dir",
            str(tmp_path / "output"),
        ]
    else:
        path = tmp_path / "pipeline.xml"
        path.write_text(
            '<pipelineConfiguration><preprocessing><extraction run="true" config="private-synthetic-config.ini" outputDir="output"><input>ref_raw.csv</input></extraction></preprocessing></pipelineConfiguration>',
            encoding="utf8",
        )
        argv = [entry, "--config", str(path)]
    assert main(argv) == 2
    lines = sink.read_text(encoding="utf8").splitlines()
    assert "|command_started " in lines[0]
    assert "|command_failed " in lines[-1]
    assert "exception_type=DuplicateSectionError" in lines[-1]
    assert "private-synthetic" not in "\n".join(lines)
    assert not (tmp_path / "output").exists()
