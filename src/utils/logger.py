"""Console output and append-only, allowlisted pipeline lifecycle records."""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

LOG_FILE = Path(__file__).resolve().parents[2] / "logs" / "pipeline.log"
_RUN_ID: ContextVar[str | None] = ContextVar("pipeline_run_id", default=None)


@contextmanager
def run_context() -> Iterator[None]:
    """Yield a logging context that shares a run ID with nested calls and restores prior state on exit."""
    token = _RUN_ID.set(_RUN_ID.get() or uuid4().hex)
    try:
        yield
    finally:
        _RUN_ID.reset(token)


# Keep CLI names in sync with the subcommands registered in src.cli.
_CLI_COMMANDS = frozenset(
    {
        "csv-header",
        "inputs-model",
        "logistic-predict",
        "logistic-train",
        "mlp-predict",
        "mlp-train",
        "multioutput-predict",
        "multioutput-train",
        "parameters-extraction",
        "pipeline",
        "plotting",
        "rosenblatt-predict",
        "rosenblatt-train",
    }
)


def _valid_failure_metadata(
    component: str, event: str, fields: dict[str, str | int]
) -> bool:
    """Accept only declared CLI-failure and admission-marker-conflict field schemas for
    persistent diagnostics.
    """
    if (component, event) == ("cli", "command_failed"):
        command = fields.get("command")
        exception_type = fields.get("exception_type")
        return (
            fields.keys() == {"command", "exception_type"}
            and type(command) is str
            and command in _CLI_COMMANDS
            and type(exception_type) is str
            and exception_type.isidentifier()
            and len(exception_type) <= 64
        )

    if (component, event) == ("timeline", "admission_marker_conflict"):
        required = {"role", "scope", "document_index", "distinct_timestamp_count"}
        allowed = required | {"previously_known_count"}
        if not required.issubset(fields) or not fields.keys() <= allowed:
            return False
        role = fields.get("role")
        if type(role) is not str or role not in {"admission_start", "admission_end"}:
            return False
        scope = fields.get("scope")
        if type(scope) is not str or scope not in {
            "within_document",
            "across_documents",
        }:
            return False
        document_index = fields.get("document_index")
        distinct_count = fields.get("distinct_timestamp_count")
        if type(document_index) is not int or document_index < 1:
            return False
        if type(distinct_count) is not int or distinct_count < 1:
            return False
        previous_count = fields.get("previously_known_count")
        if scope == "within_document":
            return "previously_known_count" not in fields and distinct_count > 1
        return (
            type(previous_count) is int and previous_count >= 1 and distinct_count == 1
        )

    return False


def _timestamp() -> str:
    """Return the current UTC time in the persistent log's second-resolution format."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(level: str, component: str, message: str) -> None:
    """Print a timestamped level, component and free-text message to the console only.
    """
    print(f"{_timestamp()}|{level}|{component}|{message}")


def _valid_problem(fields: dict[str, str | int]) -> bool:
    """Accept exactly one nonzero integer exit code or a short identifier-shaped
    exception type.
    """
    code = fields.get("exit_code")
    name = fields.get("exception_type")
    return (fields.keys() == {"exit_code"} and type(code) is int and code != 0) or (
        fields.keys() == {"exception_type"}
        and type(name) is str
        and name.isidentifier()
        and len(name) <= 64
    )


def _valid_lifecycle(
    level: str, component: str, event: str, fields: dict[str, str | int]
) -> bool:
    """Validate allowed CLI/pipeline lifecycle events and structural fields before
    persistent logging.
    """
    if not all(type(value) is str for value in (level, component, event)):
        return False
    if component == "cli":
        command = fields.get("command")
        if type(command) is not str or command not in _CLI_COMMANDS:
            return False
        if (level, event) in {
            ("INFO", "command_started"),
            ("INFO", "command_completed"),
            ("WARN", "command_interrupted"),
        }:
            return fields.keys() == {"command"}
        return (
            level == "ERROR"
            and event == "command_failed"
            and _valid_problem(
                {key: value for key, value in fields.items() if key != "command"}
            )
        )
    if component != "pipeline":
        return False
    if level == "INFO" and event in {"pipeline_started", "pipeline_completed"}:
        return not fields
    if level == "ERROR" and event == "pipeline_failed":
        return _valid_problem(fields)
    stage = fields.get("stage")
    if type(stage) is not str or stage not in {
        "csv_header",
        "extraction",
        "plotting",
        "inputs_model",
        "model",
    }:
        return False
    if "index" in fields and (
        stage != "model" or type(fields["index"]) is not int or fields["index"] < 1
    ):
        return False
    details = {
        key: value for key, value in fields.items() if key not in {"stage", "index"}
    }
    if level == "INFO" and event in {
        "stage_started",
        "stage_completed",
        "stage_skipped",
    }:
        return not details
    return level == "ERROR" and event == "stage_failed" and _valid_problem(details)


def log_event(level: str, component: str, event: str, **fields: str | int) -> None:
    """Persist only declared structural events, never arbitrary console text."""
    if not _valid_lifecycle(level, component, event, fields):
        print("Persistent pipeline log rejected invalid metadata", file=sys.stderr)
        return
    _write_record(level, component, event, fields)


def _write_record(
    level: str, component: str, event: str, fields: dict[str, str | int]
) -> None:
    """Append a timestamped structural record with the current run ID, echo non-errors
    and report file-write failures to stderr.
    """
    fields = dict(fields)
    run_id = _RUN_ID.get()
    if run_id is not None:
        fields["run"] = run_id
    details = " ".join(f"{key}={value}" for key, value in sorted(fields.items()))
    line = f"{_timestamp()}|{level}|{component}|{event} {details}".rstrip()
    if level != "ERROR":
        print(line)
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
    except OSError as error:
        kind = "error" if level == "ERROR" else "pipeline"
        print(
            f"Could not write persistent {kind} log ({type(error).__name__})",
            file=sys.stderr,
        )


def log_failure(component: str, event: str, **fields: str | int) -> None:
    """Append readable, timestamped diagnostics without clinical values."""
    if not isinstance(component, str) or not isinstance(event, str):
        print("Persistent failure log rejected invalid metadata", file=sys.stderr)
        return
    if not _valid_failure_metadata(component, event, fields):
        print("Persistent failure log rejected invalid metadata", file=sys.stderr)
        return

    _write_record("ERROR", component, event, fields)
