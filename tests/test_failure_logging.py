import json

from src.utils import logger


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

    record = json.loads(log_path.read_text(encoding="utf-8"))
    assert record["component"] == "timeline"
    assert record["event"] == "admission_marker_conflict"
    assert record["role"] == "admission_start"
    assert record["scope"] == "within_document"
    assert record["document_index"] == 2
    assert record["distinct_timestamp_count"] == 2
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

    record = json.loads(log_path.read_text(encoding="utf-8"))
    assert record["command"] == "inputs-model"
    assert record["exception_type"] == "ValueError"


def test_failure_log_appends_allowlisted_across_document_metadata(tmp_path, monkeypatch):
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

    record = json.loads(log_path.read_text(encoding="utf-8"))
    assert record["scope"] == "across_documents"
    assert record["previously_known_count"] == 1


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
        "cli", "command_failed", command="synthetic-patient", exception_type="ValueError"
    )
    logger.log_failure("timeline", "unknown_event", detail="synthetic-patient")

    assert not log_path.exists()
    assert capsys.readouterr().err.count("Persistent failure log rejected") == 4
