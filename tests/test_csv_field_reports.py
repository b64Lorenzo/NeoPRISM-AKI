"""Selected-field exports use synthetic CSVs and literal, positional values."""

import csv


def write_csv(path, headers, rows, *, delimiter=","):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream, delimiter=delimiter)
        writer.writerow(headers)
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_selected_fields_export_complete_values_summary_and_observations(tmp_path):
    from src.preprocessing.csv_header.fields import write_field_reports

    event = "epic.EVENTS.EVENT"
    procedure = "epic.INGREEP.AN_PROC_NAME"
    source = tmp_path / "inputs"
    source.mkdir()
    write_csv(
        source / "ref_13.csv",
        ["time", event, procedure, event],
        [
            ["100", "admission start", "procedure A", " Literal Value "],
            ["101", "", "procedure A", "admission start"],
        ],
    )
    write_csv(source / "ref_14.csv", [procedure], [["procedure B"]])
    output = tmp_path / "reports"

    stats = write_field_reports([source], output, [event, procedure])

    assert stats == {"files": 2, "selected_fields": 2, "observations": 7}
    summary = {
        row["source_field"]: row for row in read_csv(output / "field_summary.csv")
    }
    assert summary[event]["files_with_field"] == "1"
    assert summary[event]["files_without_field"] == "1"
    assert summary[event]["columns"] == "2"
    assert summary[event]["observations"] == "4"
    assert summary[event]["empty_cells"] == "1"
    assert summary[event]["distinct_values"] == "3"
    assert summary[procedure]["observations"] == "3"
    values = {
        (row["source_field"], row["value"]): int(row["occurrences"])
        for row in read_csv(output / "field_values.csv")
    }
    assert values == {
        (event, "admission start"): 2,
        (event, " Literal Value "): 1,
        (event, ""): 1,
        (procedure, "procedure A"): 2,
        (procedure, "procedure B"): 1,
    }
    observations = read_csv(output / "field_observations.csv")
    assert len(observations) == 7
    assert {row["column"] for row in observations if row["source_field"] == event} == {
        "2",
        "4",
    }
    assert {row["file"] for row in observations} == {"ref_13.csv", "ref_14.csv"}
    assert [row["record"] for row in observations[:3]] == ["1", "1", "1"]


def test_tab_delimiter_is_taken_from_header_not_commas_in_labels(tmp_path):
    from src.preprocessing.csv_header.fields import write_field_reports

    event = "epic.EVENTS.EVENT"
    source = tmp_path / "source.csv"
    write_csv(
        source,
        ["text,a,b,c,d,e,f,g", event],
        [["v,a,b,c,d,e,f,g", "admission\nstart"]],
        delimiter="\t",
    )
    output = tmp_path / "reports"
    assert write_field_reports([source], output, [event])["observations"] == 1
    assert read_csv(output / "field_observations.csv")[0]["value"] == "admission\nstart"


def test_short_cells_and_absent_columns_are_not_fabricated_values(tmp_path):
    from src.preprocessing.csv_header.fields import write_field_reports

    source = tmp_path / "source.csv"
    write_csv(source, ["chosen", "other"], [[""], [], ["NA"], ["=UNTRUSTED()"]])
    output = tmp_path / "reports"
    write_field_reports([source], output, ["chosen", "absent"])
    summary = {
        row["source_field"]: row for row in read_csv(output / "field_summary.csv")
    }
    assert summary["chosen"]["empty_cells"] == "1"
    assert summary["chosen"]["unavailable_cells"] == "1"
    assert summary["absent"]["files_without_field"] == "1"
    assert summary["absent"]["observations"] == "0"
    assert summary["absent"]["distinct_values"] == "0"
    values = {row["value"] for row in read_csv(output / "field_values.csv")}
    assert values == {"", "NA", "=UNTRUSTED()"}
    assert [
        row["cell_present"] for row in read_csv(output / "field_observations.csv")
    ] == ["true", "false", "true", "true"]


def test_late_cp1252_value_is_not_misdecoded_as_utf8(tmp_path):
    from src.preprocessing.csv_header.fields import write_field_reports

    source = tmp_path / "source.csv"
    prefix = b"plain ASCII value\n" * 5000
    assert len(prefix) > 65536
    source.write_bytes(b"chosen\n" + prefix + "caf\u00e9\n".encode("cp1252"))
    output = tmp_path / "reports"
    write_field_reports([source], output, ["chosen"])
    assert "caf\u00e9" in {row["value"] for row in read_csv(output / "field_values.csv")}


def test_read_failure_preserves_previous_report_generation(tmp_path):
    import pytest

    from src.preprocessing.csv_header.fields import write_field_reports

    source = tmp_path / "source.csv"
    source.write_text('chosen\ngood\n"unterminated\n', encoding="utf8")
    output = tmp_path / "reports"
    output.mkdir()
    names = ["field_observations.csv", "field_values.csv", "field_summary.csv"]
    before = {name: b"previous synthetic report\n" for name in names}
    for name, value in before.items():
        (output / name).write_bytes(value)
    with pytest.raises(csv.Error):
        write_field_reports([source], output, ["chosen"])
    assert {name: (output / name).read_bytes() for name in names} == before


def test_report_hardlink_cannot_overwrite_an_input(tmp_path):
    import os

    import pytest

    from src.preprocessing.csv_header.fields import write_field_reports

    source = tmp_path / "source.csv"
    write_csv(source, ["chosen"], [["synthetic value"]])
    before = source.read_bytes()
    output = tmp_path / "reports"
    output.mkdir()
    os.link(source, output / "field_values.csv")
    with pytest.raises(ValueError, match="input|overlap"):
        write_field_reports([source], output, ["chosen"])
    assert source.read_bytes() == before
    assert not (output / "field_observations.csv").exists()


def test_header_only_cli_never_runs_event_row_inventory(tmp_path, monkeypatch):
    import src.preprocessing.csv_header.run as header_command
    from src.cli import main
    from src.utils import logger

    monkeypatch.setattr(logger, "LOG_FILE", tmp_path / "pipeline.log")
    source = tmp_path / "ref_synthetic.csv"
    source.write_text('epic.EVENTS.EVENT\n"unread malformed row\n', encoding="utf8")

    def no_row_scan(*args, **kwargs):
        raise AssertionError("Header-only inspection must not scan clinical rows")

    monkeypatch.setattr(
        header_command, "write_event_reports", no_row_scan, raising=False
    )
    output = tmp_path / "headers"
    assert (
        main(["csv-header", "--input", str(source), "--output-dir", str(output)]) == 0
    )
    assert (output / "header_inventory.csv").is_file()
    assert not (output / "event_values.csv").exists()
    assert not (output / "field_observations.csv").exists()


def test_cli_extracts_only_explicitly_chosen_fields(tmp_path, monkeypatch):
    from src.cli import main
    from src.utils import logger

    monkeypatch.setattr(logger, "LOG_FILE", tmp_path / "pipeline.log")
    source = tmp_path / "ref_synthetic.csv"
    write_csv(
        source,
        ["epic.EVENTS.EVENT", "unselected"],
        [["admission start", "synthetic-private-value"]],
    )
    output = tmp_path / "reports"
    assert (
        main(
            [
                "csv-header",
                "--input",
                str(source),
                "--output-dir",
                str(output),
                "--field",
                "epic.EVENTS.EVENT",
            ]
        )
        == 0
    )
    assert read_csv(output / "field_values.csv")[0]["value"] == "admission start"
    assert "synthetic-private-value" not in "".join(
        path.read_text(encoding="utf8") for path in output.glob("*.csv")
    )
    assert "admission start" not in (tmp_path / "pipeline.log").read_text(
        encoding="utf8"
    )
