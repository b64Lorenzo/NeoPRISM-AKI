"""Synthetic contracts for configurable source-recorded death flags."""

import csv
import os
import subprocess
import sys
from pathlib import Path

from src.preprocessing.parameters.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "parameters.mortality.example.ini"
SOURCE_FIELD = "q_umcg_aki_marco.adm_deceased"


def test_mortality_template_extracts_configured_boolean_status(tmp_path):
    assert CONFIG.is_file()
    config = load_config(CONFIG)
    parameter = next(item for item in config.parameters if item.id == "recorded_deceased")
    assert parameter.phases == ("unphased",)
    assert parameter.source_fields == (SOURCE_FIELD,)
    assert parameter.type == "bool"
    assert parameter.timed is False
    assert config.strict_columns is True

    source = tmp_path / "ref_synthetic.csv"
    values = [
        "1", "1.0", "true", "yes", "y", "dead", "deceased", "died",
        "0", "0.0", "false", "no", "n", "alive", "unknown", "",
    ]
    with source.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow([SOURCE_FIELD])
        writer.writerows([[value] for value in values])

    output = tmp_path / "extracted"
    completed = subprocess.run(
        [
            sys.executable, "-m", "src.cli", "parameters-extraction",
            "--input", str(source), "--config", str(CONFIG), "--output-dir", str(output),
        ],
        cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT)),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

    with (output / "unphased" / "ref_synthetic.csv").open(
        newline="", encoding="utf8"
    ) as stream:
        rows = list(csv.DictReader(stream))

    assert [row["value"] for row in rows] == [
        "true", "true", "true", "true", "true", "true", "true", "true",
        "false", "false", "false", "false", "false", "false",
    ]
    assert {row["parameter_id"] for row in rows} == {"recorded_deceased"}
    assert {row["source_field"] for row in rows} == {SOURCE_FIELD}
    assert all(row["time_minutes"] == "" for row in rows)


def test_mortality_template_fails_if_the_configured_header_is_absent(tmp_path):
    source = tmp_path / "ref_synthetic.csv"
    source.write_text("different_header\nvalue\n", encoding="utf8")
    output = tmp_path / "extracted"

    completed = subprocess.run(
        [
            sys.executable, "-m", "src.cli", "parameters-extraction",
            "--input", str(source), "--config", str(CONFIG), "--output-dir", str(output),
        ],
        cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT)),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert completed.returncode != 0
    assert "Missing source columns for recorded_deceased" in completed.stdout + completed.stderr
    assert not output.exists()


def test_recorded_deceased_is_forbidden_as_a_model_predictor():
    from src.models.contracts import is_forbidden_predictor

    assert is_forbidden_predictor("recorded_deceased")
