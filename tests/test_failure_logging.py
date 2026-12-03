import re
from datetime import UTC, datetime

from src.cli import main
from src.utils import logger


def _read_record(line):
    assert not any(character in line for character in '{}"')
    timestamp, level, component, message = line.split("|", 3)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", timestamp)
    assert datetime.fromisoformat(timestamp).tzinfo is UTC
    event, *details = message.split()
    return {
        "timestamp": timestamp,
        "level": level,
        "component": component,
        "event": event,
        **dict(item.split("=", 1) for item in details),
    }


def test_failure_log_appends_allowlisted_timeline_metadata(tmp_path, monkeypatch):
    log_path = tmp_path / "logs" / "pipeline.log"
    monkeypatch.setattr(logger, "LOG_FILE", log_path)

    logger.log_failure(
        "timeline",
        "admission_marker_conflict",
        role="admission_start",
        scope="within_document",
        document_index=2,
        distinct_timestamp_count=2,
    )

    record = _read_record(log_path.read_text(encoding="utf-8").strip())
    assert record["component"] == "timeline"
    assert record["event"] == "admission_marker_conflict"
    assert record["role"] == "admission_start"
    assert record["scope"] == "within_document"
    assert record["document_index"] == "2"
    assert record["distinct_timestamp_count"] == "2"
    assert set(record) == {
        "timestamp",
        "level",
        "component",
        "event",
        "role",
        "scope",
        "document_index",
        "distinct_timestamp_count",
    }


def test_failure_log_appends_allowlisted_cli_metadata(tmp_path, monkeypatch):
    log_path = tmp_path / "pipeline.log"
    monkeypatch.setattr(logger, "LOG_FILE", log_path)

    logger.log_failure(
        "cli", "command_failed", command="inputs-model", exception_type="ValueError"
    )

    record = _read_record(log_path.read_text(encoding="utf-8").strip())
    assert record["command"] == "inputs-model"
    assert record["exception_type"] == "ValueError"


def test_failure_log_appends_allowlisted_across_document_metadata(
    tmp_path, monkeypatch
):
    log_path = tmp_path / "pipeline.log"
    monkeypatch.setattr(logger, "LOG_FILE", log_path)

    logger.log_failure(
        "timeline",
        "admission_marker_conflict",
        role="admission_end",
        scope="across_documents",
        document_index=2,
        distinct_timestamp_count=1,
        previously_known_count=1,
    )

    record = _read_record(log_path.read_text(encoding="utf-8").strip())
    assert record["scope"] == "across_documents"
    assert record["previously_known_count"] == "1"


def test_failure_log_rejects_unknown_fields_events_and_unsafe_values(
    tmp_path, monkeypatch, capsys
):
    log_path = tmp_path / "pipeline.log"
    monkeypatch.setattr(logger, "LOG_FILE", log_path)

    logger.log_failure(
        "timeline",
        "admission_marker_conflict",
        role="admission_start",
        scope="within_document",
        document_index=1,
        distinct_timestamp_count=2,
        patient_id="synthetic-patient",
    )
    logger.log_failure(
        "timeline",
        "admission_marker_conflict",
        role="synthetic-patient",
        scope="within_document",
        document_index=1,
        distinct_timestamp_count=2,
    )
    logger.log_failure(
        "cli",
        "command_failed",
        command="synthetic-patient",
        exception_type="ValueError",
    )
    logger.log_failure("timeline", "unknown_event", detail="synthetic-patient")

    assert not log_path.exists()
    assert capsys.readouterr().err.count("Persistent failure log rejected") == 4


def test_cli_failure_log_uses_only_allowlisted_metadata(tmp_path, monkeypatch):
    log_path = tmp_path / "logs/pipeline.log"
    monkeypatch.setattr(logger, "LOG_FILE", log_path)
    config = tmp_path / "parameters.ini"
    config.write_text(
        """[settings]
[timestamps]
fields = timestamp
[boundary.operation_start]
fields = event
phrases = operation start
[boundary.operation_end]
fields = event
phrases = operation end
[parameter.reading]
phase = intraoperative
source_fields = reading
type = numeric
timed = true
""",
        encoding="utf8",
    )
    source = tmp_path / "synthetic patient.csv"
    source.write_text(
        "timestamp,event,reading\n100,operation start,1\n160,operation end,2\n",
        encoding="utf8",
    )

    assert (
        main(
            [
                "parameters-extraction",
                "--input",
                str(source),
                "--config",
                str(config),
                "--output-dir",
                str(tmp_path / "output"),
            ]
        )
        == 2
    )

    records = [
        _read_record(line) for line in log_path.read_text(encoding="utf8").splitlines()
    ]
    assert len(records) == 2
    assert records[0]["event"] == "command_started"
    assert records[1]["event"] == "command_failed"
    assert records[1]["command"] == "parameters-extraction"
    assert records[1]["exception_type"] == "ValueError"
    assert records[0]["run"] == records[1]["run"]
    assert set(records[1]) == {
        "timestamp",
        "level",
        "component",
        "event",
        "command",
        "exception_type",
        "run",
    }
    assert "synthetic patient" not in log_path.read_text(encoding="utf8")


def test_failure_log_uses_solar_twin_timestamp_prefixed_text(tmp_path, monkeypatch):
    log_path = tmp_path / "pipeline.log"
    monkeypatch.setattr(logger, "LOG_FILE", log_path)

    class FixedClock:
        @staticmethod
        def now(tz):
            assert tz is UTC
            return datetime(2026, 1, 2, 3, 4, 5, 678901, tzinfo=UTC)

    monkeypatch.setattr(logger, "datetime", FixedClock)
    logger.log_failure(
        "cli", "command_failed", command="pipeline", exception_type="ValueError"
    )

    assert log_path.read_text(encoding="utf8") == (
        "2026-01-02T03:04:05Z|ERROR|cli|command_failed "
        "command=pipeline exception_type=ValueError\n"
    )


def test_failure_log_appends_without_rewriting_existing_history(tmp_path, monkeypatch):
    log_path = tmp_path / "pipeline.log"
    history = '{"event":"previous_entry"}\n'
    log_path.write_text(history, encoding="utf8")
    monkeypatch.setattr(logger, "LOG_FILE", log_path)

    logger.log_failure(
        "cli", "command_failed", command="pipeline", exception_type="RuntimeError"
    )

    text = log_path.read_text(encoding="utf8")
    assert text.startswith(history)
    lines = text.splitlines()
    assert len(lines) == 2
    assert _read_record(lines[1])["exception_type"] == "RuntimeError"


def test_failure_log_rejects_control_character_injection(tmp_path, monkeypatch, capsys):
    log_path = tmp_path / "pipeline.log"
    monkeypatch.setattr(logger, "LOG_FILE", log_path)
    unsafe = [
        f"ValueError{chr(10)}forged_entry",
        f"ValueError{chr(13)}forged_entry",
        f"ValueError{chr(27)}[31m",
        f"ValueError{chr(133)}forged_entry",
        "ValueError|forged_entry",
    ]

    for exception_type in unsafe:
        logger.log_failure(
            "cli", "command_failed", command="pipeline", exception_type=exception_type
        )

    assert not log_path.exists()
    assert capsys.readouterr().err.count("Persistent failure log rejected") == len(
        unsafe
    )


def test_failure_log_write_error_does_not_replace_original_failure(
    tmp_path, monkeypatch, capsys
):
    log_path = tmp_path / "pipeline.log"
    log_path.mkdir()
    monkeypatch.setattr(logger, "LOG_FILE", log_path)

    logger.log_failure(
        "cli", "command_failed", command="pipeline", exception_type="ValueError"
    )

    assert "Could not write persistent error log" in capsys.readouterr().err


def test_console_log_uses_the_same_utc_timestamp_prefix(capsys):
    logger.log("INFO", "cli", "synthetic_event")

    record = _read_record(capsys.readouterr().out.strip())
    assert record["level"] == "INFO"
    assert record["component"] == "cli"
    assert record["event"] == "synthetic_event"
