"""CLI entry point for CSV header inventory."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from src.preprocessing.csv_header.events import write_event_reports
from src.preprocessing.csv_header.fields import field_report_names, write_field_reports
from src.preprocessing.csv_header.inventory import write_csv_header_descriptions
from src.preprocessing.csv_header.publication import (
    discover_report_inputs,
    validate_report_targets,
)
from src.utils.logger import log
from src.utils.patient_files import DEFAULT_GROUPING, GROUPING_POLICIES


def register_parser(
    commands: argparse._SubParsersAction,
) -> None:
    """Register header inventory options and explicit selected-field/event scans."""
    parser = commands.add_parser(
        "csv-header",
        help="Inspect headers; read values only for explicitly selected fields.",
    )

    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="Input CSV files or directories.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/csv_header"),
        help="Directory for generated reports.",
    )

    parser.add_argument(
        "--inventory-output",
        type=Path,
        default=None,
        help="Optional path for the inventory CSV.",
    )

    parser.add_argument(
        "--summary-output",
        type=Path,
        default=None,
        help="Optional path for the Markdown summary.",
    )

    parser.add_argument(
        "--field",
        "--fields",
        dest="fields",
        action="extend",
        nargs="+",
        default=[],
        help="Exact source field names. Generates private CSV and individual Markdown reports; may be repeated.",
    )
    parser.add_argument(
        "--grouping",
        choices=GROUPING_POLICIES,
        default=DEFAULT_GROUPING,
        help="Patient convention: ref_<patient-id>[_<N>|_partN|_part_N].csv; a final _N marks a part (e.g. ref_12_1 = patient 12, part 1); ref is the only supported policy.",
    )
    parser.add_argument(
        "--event-reports",
        action="store_true",
        help="Explicitly enable the legacy Epic event/patient reports (reads rows).",
    )
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    """Preflight declared paths, stage/publish requested private reports, and return success."""
    raw_output = Path(args.output_dir)
    output_dir = raw_output.resolve()
    fields = tuple(getattr(args, "fields", ()) or ())
    grouping = getattr(args, "grouping", DEFAULT_GROUPING)
    legacy_events = getattr(args, "event_reports", False)
    targets = {
        "header_inventory.csv": getattr(args, "inventory_output", None)
        or raw_output / "header_inventory.csv",
        "header_summary.md": getattr(args, "summary_output", None)
        or raw_output / "header_summary.md",
    }
    if fields:
        targets.update({name: raw_output / name for name in field_report_names(fields)})
    if legacy_events:
        targets.update(
            {
                name: raw_output / name
                for name in (
                    "event_values.csv",
                    "patient_events.csv",
                    "event_values_summary.md",
                )
            }
        )
    files = discover_report_inputs(args.input, output_dir)
    resolved = validate_report_targets(targets.values(), files)
    if not files:
        raise ValueError("No CSV files found")
    output_dir.mkdir(parents=True, exist_ok=True)
    log("INFO", "csv_header", "Starting CSV header analysis")
    with TemporaryDirectory(prefix=".inventory-", dir=output_dir) as temporary:
        staged = Path(temporary)
        stats = write_csv_header_descriptions(
            inputs=args.input,
            output_directory=output_dir,
            inventory_output=staged / "header_inventory.csv",
            summary_output=staged / "header_summary.md",
            grouping=grouping,
        )
        if fields:
            write_field_reports(
                args.input, staged, fields, exclude_directory=output_dir, grouping=grouping
            )
        if legacy_events:
            write_event_reports(
                args.input, staged, grouping=grouping, exclude_directory=output_dir
            )
        with (staged / "header_summary.md").open("a", encoding="utf8") as summary:
            summary.write("\n## This invocation\n\n")
            summary.write(
                "Selected-field reports read explicitly requested cells and contain private raw values. Each selected field has an individual Markdown summary.\n"
                if fields
                else "No selected-field reports were refreshed. Existing selected-field reports, if any, are retained unchanged.\n"
            )
            if legacy_events:
                summary.write(
                    "Legacy event reports were explicitly requested and read event rows.\n"
                )
            summary.write("\nGenerated files: " + ", ".join(targets) + ".\n")
        validate_report_targets(resolved, files)
        for name, target in zip(targets, resolved):
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged / name, target)
    log(
        "INFO",
        "csv_header",
        f"Processed {stats['files']} CSV files; found {stats['unique_headers']} distinct headers",
    )
    return 0
