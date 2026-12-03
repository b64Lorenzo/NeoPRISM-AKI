"""Synthetic lifecycle logging checks; never run the clinical pipeline config."""

import re

from src.cli import main
from src.utils import logger


def records(path):
    parsed = []
    for line in path.read_text(encoding="utf8").splitlines():
        timestamp, level, component, message = line.split("|", 3)
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", timestamp)
        event, *details = message.split()
        parsed.append(
            {
                "level": level,
                "component": component,
                "event": event,
                **dict(item.split("=", 1) for item in details),
            }
        )
    return parsed


def test_pipeline_start_is_durable_before_configuration_loading(tmp_path, monkeypatch):
    import src.pipeline.run as pipeline

    sink = tmp_path / "logs/pipeline.log"
    monkeypatch.setattr(logger, "LOG_FILE", sink)
    config = tmp_path / "pipeline.xml"
    config.write_text("<pipelineConfiguration/>", encoding="utf8")
    original_load = pipeline.load_config

    def checked_load(*args, **kwargs):
        assert sink.is_file(), (
            "The log must exist before loading the pipeline configuration"
        )
        assert records(sink)[0]["event"] == "command_started"
        return original_load(*args, **kwargs)

    monkeypatch.setattr(pipeline, "load_config", checked_load)
    assert main(["pipeline", "--config", str(config)]) == 0
    rows = records(sink)
    assert rows[-1]["event"] == "command_completed"
    assert len({row["run"] for row in rows}) == 1
    assert re.fullmatch(r"[0-9a-f]{32}", rows[0]["run"])
    assert str(tmp_path) not in sink.read_text(encoding="utf8")


def test_stage_progress_is_durable_before_the_stage_runs(tmp_path, monkeypatch):
    import src.preprocessing.plotting.run as plotting

    sink = tmp_path / "pipeline.log"
    monkeypatch.setattr(logger, "LOG_FILE", sink)
    config = tmp_path / "pipeline.xml"
    config.write_text(
        '<pipelineConfiguration><preprocessing><plotting config="unused.ini" run="true"/></preprocessing></pipelineConfiguration>',
        encoding="utf8",
    )

    def checked_plotting(args):
        assert any(
            row["event"] == "stage_started" and row["stage"] == "plotting"
            for row in records(sink)
        )
        return 0

    monkeypatch.setattr(plotting, "run", checked_plotting)
    assert main(["pipeline", "--config", str(config)]) == 0
    rows = records(sink)
    assert [row["event"] for row in rows] == [
        "command_started",
        "pipeline_started",
        "stage_started",
        "stage_completed",
        "pipeline_completed",
        "command_completed",
    ]
    assert len({row["run"] for row in rows}) == 1


def test_nonzero_stage_result_is_failed_not_completed(tmp_path, monkeypatch):
    import src.preprocessing.plotting.run as plotting

    sink = tmp_path / "pipeline.log"
    monkeypatch.setattr(logger, "LOG_FILE", sink)
    config = tmp_path / "pipeline.xml"
    config.write_text(
        '<pipelineConfiguration><preprocessing><plotting config="unused.ini" run="true"/></preprocessing></pipelineConfiguration>',
        encoding="utf8",
    )
    monkeypatch.setattr(plotting, "run", lambda args: 7)
    assert main(["pipeline", "--config", str(config)]) == 7
    rows = records(sink)
    assert rows[-1]["event"] == "command_failed"
    assert rows[-1]["exit_code"] == "7"
    assert not any(
        row["event"] in {"command_completed", "stage_completed", "pipeline_completed"}
        for row in rows
    )


def test_early_failure_has_start_and_safe_failure_records(tmp_path, monkeypatch):
    sink = tmp_path / "pipeline.log"
    monkeypatch.setattr(logger, "LOG_FILE", sink)
    assert (
        main(["pipeline", "--config", str(tmp_path / "synthetic-private-config.xml")])
        == 2
    )
    rows = records(sink)
    assert rows[0]["event"] == "command_started"
    assert rows[-1]["event"] == "command_failed"
    assert rows[-1]["exception_type"] == "FileNotFoundError"
    assert "synthetic-private-config" not in sink.read_text(encoding="utf8")
    assert len({row["run"] for row in rows}) == 1


def test_interrupt_is_logged_and_run_context_does_not_leak(tmp_path, monkeypatch):
    import src.pipeline.run as pipeline

    sink = tmp_path / "pipeline.log"
    monkeypatch.setattr(logger, "LOG_FILE", sink)

    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(pipeline, "load_config", interrupted)
    assert main(["pipeline", "--config", "not-opened.xml"]) == 130
    assert records(sink)[-1]["event"] == "command_interrupted"
    assert logger._RUN_ID.get() is None


def test_repeated_api_runs_append_history_with_distinct_run_ids(tmp_path, monkeypatch):
    from src.pipeline.run import run_pipeline

    sink = tmp_path / "pipeline.log"
    history = '{"event":"preserved_legacy_history"}\n'
    sink.write_text(history, encoding="utf8")
    monkeypatch.setattr(logger, "LOG_FILE", sink)
    config = tmp_path / "pipeline.xml"
    config.write_text("<pipelineConfiguration/>", encoding="utf8")
    assert run_pipeline(config) == 0
    assert run_pipeline(config) == 0
    text = sink.read_text(encoding="utf8")
    assert text.startswith(history)
    lines = text.splitlines()[1:]
    assert len(lines) == 4
    ids = [line.split("run=", 1)[1] for line in lines]
    assert ids[0] == ids[1] and ids[2] == ids[3] and ids[0] != ids[2]
    assert logger._RUN_ID.get() is None


def test_lifecycle_rejects_private_or_untyped_metadata(tmp_path, monkeypatch, capsys):
    sink = tmp_path / "pipeline.log"
    monkeypatch.setattr(logger, "LOG_FILE", sink)
    logger.log_event(
        "INFO", "cli", "command_started", command="pipeline", path="synthetic-private"
    )
    logger.log_event("INFO", "pipeline", "stage_started", stage="synthetic-private")
    logger.log_event(
        "ERROR", "cli", "command_failed", command="pipeline", exit_code=True
    )
    logger.log_event(
        "INFO",
        "pipeline",
        "stage_completed",
        stage="extraction",
        patient_id="synthetic-private",
    )
    assert not sink.exists()
    assert capsys.readouterr().err.count("rejected invalid metadata") == 4
