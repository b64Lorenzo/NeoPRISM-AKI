"""Main command-line interface for the AKI/KDIGO pipeline."""

from __future__ import annotations

import argparse
import configparser
import csv
import sys

from src.models.rosenblatt_perceptron.run import register_parser as register_rosenblatt
from src.models.run import register_parser as register_classifiers
from src.pipeline.run import register_parser as register_pipeline
from src.preprocessing.csv_header.run import register_parser as register_csv_header
from src.preprocessing.inputsModel.run import register_parser as register_inputs_model
from src.preprocessing.parameters.run import (
    register_parser as register_parameters,
)
from src.preprocessing.plotting.run import (
    register_parser as register_plotting,
)
from src.utils.logger import log, log_event, log_failure, run_context


def build_parser() -> argparse.ArgumentParser:
    """Build the root argument parser with preprocessing, model and XML pipeline
    subcommands.
    """
    parser = argparse.ArgumentParser(
        prog="pattern-recognition",
        description="AKI/KDIGO prediction pipeline.",
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    register_csv_header(commands)
    register_parameters(commands)
    register_plotting(commands)
    register_inputs_model(commands)
    register_rosenblatt(commands)
    register_classifiers(commands)
    register_pipeline(commands)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse argv and run its command within a logged invocation; return the command
    status, 130 on interruption or 2 for handled errors.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    with run_context():
        log_event("INFO", "cli", "command_started", command=args.command)
        try:
            result = args.handler(args)
            if result:
                log_event(
                    "ERROR",
                    "cli",
                    "command_failed",
                    command=args.command,
                    exit_code=result,
                )
                return result
            log_event("INFO", "cli", "command_completed", command=args.command)
            return 0 if result is None else result

        except KeyboardInterrupt:
            log_event("WARN", "cli", "command_interrupted", command=args.command)
            return 130

        except (
            configparser.Error,
            csv.Error,
            OSError,
            ValueError,
            RuntimeError,
        ) as error:
            log_failure(
                "cli",
                "command_failed",
                command=args.command,
                exception_type=type(error).__name__,
            )
            log("ERROR", "cli", f"{type(error).__name__}: {error}")
            print(f"Error: {error}", file=sys.stderr)
            return 2


if __name__ == "__main__":
    raise SystemExit(main())
