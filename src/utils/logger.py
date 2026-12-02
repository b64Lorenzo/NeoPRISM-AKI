"""Console logging and a privacy-conscious persistent failure log."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

LOG_FILE = Path(__file__).resolve().parents[2] / "logs" / "pipeline.log"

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
        if type(scope) is not str or scope not in {"within_document", "across_documents"}:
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
        return type(previous_count) is int and previous_count >= 1 and distinct_count == 1

    return False


def log(level: str, component: str, message: str) -> None:
    print(f"{datetime.now(UTC).isoformat()}|{level}|{component}|{message}")


def log_failure(component: str, event: str, **fields: str | int) -> None:
    """Append event-specific allowlisted diagnostics without clinical values."""
    if not isinstance(component, str) or not isinstance(event, str):
        print("Persistent failure log rejected invalid metadata", file=sys.stderr)
        return
    if not _valid_failure_metadata(component, event, fields):
        print("Persistent failure log rejected invalid metadata", file=sys.stderr)
        return

    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "level": "ERROR",
        "component": component,
        "event": event,
        **fields,
    }
    line = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
    except OSError as error:
        print(
            f"Could not write persistent error log to {LOG_FILE} "
            f"({type(error).__name__})",
            file=sys.stderr,
        )
