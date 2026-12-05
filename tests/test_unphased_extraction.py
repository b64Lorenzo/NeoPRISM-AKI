"""Synthetic, phase-independent extraction; no clinical source files."""

import csv
import os
import subprocess
import sys
from pathlib import Path

from src.preprocessing.parameters.extractor import extract_parameters


def test_untimed_unphased_parameter_needs_no_operation_or_timestamp_config(tmp_path):
    source = tmp_path / "ref_synthetic.csv"
    with source.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["procedure_name"])
        writer.writerows([["001"], ["repair"], ["NA"]])
    config = tmp_path / "parameters.ini"
    config.write_text(
        """[settings]
strict_columns = true
[parameter.anprocname]
source_fields = procedure_name
type = str
timed = false
""",
        encoding="utf8",
    )
    output = tmp_path / "extracted"
    result = extract_parameters([source], output, config)
    with (output / "unphased/ref_synthetic.csv").open(
        newline="", encoding="utf8"
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert [row["value"] for row in rows] == ["001", "repair"]
    assert all(row["parameter_id"] == "anprocname" for row in rows)
    assert all(row["time_minutes"] == "" for row in rows)
    assert result["readings"] == 2


def test_timed_unphased_parameter_uses_declared_observation_origin(tmp_path):
    source = tmp_path / "ref_synthetic.csv"
    source.write_text("unixtime,reading\n160,22\n100,21\n", encoding="utf8")
    config = tmp_path / "parameters.ini"
    config.write_text(
        """[settings]
[parameter.temperature]
phase = none
source_fields = reading
type = numeric
timed = true
""",
        encoding="utf8",
    )
    output = tmp_path / "extracted"
    extract_parameters([source], output, config)
    with (output / "unphased/ref_synthetic.csv").open(
        newline="", encoding="utf8"
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert [row["time_minutes"] for row in rows] == ["0", "1"]
    assert [row["value"] for row in rows] == ["21", "22"]
    with (output / "summary.csv").open(newline="", encoding="utf8") as stream:
        summary = next(csv.DictReader(stream))
    assert summary["time_origin_kind"] == "first_observation"
    assert summary["operation_start_minutes"] == ""


def test_actual_unphased_extraction_cli_without_operation_markers(tmp_path):
    source = tmp_path / "ref_synthetic.csv"
    source.write_text("procedure_name\nrepair\n", encoding="utf8")
    config = tmp_path / "parameters.ini"
    config.write_text("[settings]\n[parameter.anprocname]\nsource_fields=procedure_name\ntype=str\ntimed=false\n", encoding="utf8")
    output = tmp_path / "out"
    environment = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    completed = subprocess.run(
        [sys.executable, "-m", "src.cli", "parameters-extraction", "--input", str(source),
         "--config", str(config), "--output-dir", str(output)],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=30, check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    with (output / "unphased/ref_synthetic.csv").open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["parameter_id"], r["value"]) for r in rows] == [("anprocname", "repair")]
