"""Sequential orchestration without changing the existing command contracts."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from src.pipeline.config import PreprocessingConfig, load_config
from src.pipeline.registry import ModelRegistry
from src.utils.logger import log_event, run_context


def _execute_stage(
    stage: str, callback: Callable[[], int | None], *, index: int | None = None
) -> int:
    """Invoke a stage callback with lifecycle logging; normalize success to zero, return
    failures and re-raise logged exceptions.
    """
    fields: dict[str, str | int] = {"stage": stage}
    if index is not None:
        fields["index"] = index
    log_event("INFO", "pipeline", "stage_started", **fields)
    try:
        result = callback()
    except BaseException as error:
        log_event(
            "ERROR",
            "pipeline",
            "stage_failed",
            **fields,
            exception_type=type(error).__name__,
        )
        raise
    if result:
        log_event("ERROR", "pipeline", "stage_failed", **fields, exit_code=result)
        return result
    log_event("INFO", "pipeline", "stage_completed", **fields)
    return 0


def _run_preprocessing(config: PreprocessingConfig) -> int:
    """Run enabled inventory, extraction, plotting and input-building stages in order;
    stop at the first nonzero status.
    """
    if config.csv_header is not None:
        header = config.csv_header
        if header.run:
            from src.preprocessing.csv_header.run import run as inventory

            result = _execute_stage(
                "csv_header",
                lambda: inventory(
                    argparse.Namespace(
                        input=list(header.inputs),
                        output_dir=header.output_dir,
                        fields=header.fields,
                        grouping=header.grouping,
                    )
                ),
            )
            if result:
                return result
        else:
            log_event("INFO", "pipeline", "stage_skipped", stage="csv_header")
    if config.extraction is not None and config.extraction.run:
        from src.preprocessing.parameters.run import run as extract

        stage = config.extraction
        result = _execute_stage(
            "extraction",
            lambda: extract(
                argparse.Namespace(
                    input=list(stage.inputs),
                    config=stage.config,
                    output_dir=stage.output_dir,
                )
            ),
        )
        if result:
            return result
    if config.plotting is not None and config.plotting.run:
        from src.preprocessing.plotting.run import run as plot

        plot_config = config.plotting
        result = _execute_stage(
            "plotting", lambda: plot(argparse.Namespace(config=plot_config.config))
        )
        if result:
            return result
    if config.inputs_model is not None and config.inputs_model.run:
        from src.preprocessing.inputsModel.run import run as build_inputs

        stage_inputs = config.inputs_model
        result = _execute_stage(
            "inputs_model",
            lambda: build_inputs(
                argparse.Namespace(
                    config=stage_inputs.config, unlabeled=stage_inputs.unlabeled
                )
            ),
        )
        if result:
            return result
    return 0


def _execute_pipeline(
    config_path: str | Path, registry: ModelRegistry | None = None
) -> int:
    """Validate every XML entry, then run enabled stages and models in order.

    Enabled model INIs are preflighted, disabled references are not opened.
    Clinical INIs are left to their stages. Matrix existence is checked only
    after preprocessing, immediately before that model's handler is invoked.
    """
    config = load_config(config_path, registry)
    if config.preprocessing is not None:
        stage_result = _run_preprocessing(config.preprocessing)
        if stage_result:
            return stage_result
    for index, step in enumerate(config.models, start=1):
        if not step.config.run:
            log_event("INFO", "pipeline", "stage_skipped", stage="model", index=index)
            continue
        if not step.config.input_matrix.is_file():
            raise ValueError(f"Input matrix is not a file for model {step.config.id}")
        result = _execute_stage("model", step.execute, index=index)
        if result:
            return result
    return 0


def run_pipeline(config_path: str | Path, registry: ModelRegistry | None = None) -> int:
    """Run enabled XML stages from config_path under a scoped run ID; log lifecycle events, return stage status and re-raise logged failures."""
    with run_context():
        log_event("INFO", "pipeline", "pipeline_started")
        try:
            result = _execute_pipeline(config_path, registry)
        except BaseException as error:
            log_event(
                "ERROR",
                "pipeline",
                "pipeline_failed",
                exception_type=type(error).__name__,
            )
            raise
        if result:
            log_event("ERROR", "pipeline", "pipeline_failed", exit_code=result)
        else:
            log_event("INFO", "pipeline", "pipeline_completed")
        return result


def run(args: argparse.Namespace) -> int:
    """Run the pipeline selected by parsed CLI arguments and return its exit status."""
    return run_pipeline(args.config)


def register_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the pipeline subcommand, XML configuration option and dispatch handler.
    """
    parser = subparsers.add_parser(
        "pipeline", help="Run enabled steps from an XML configuration"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/pipeline.xml"),
        help="Pipeline XML; paths in XML are relative to this file.",
    )
    parser.set_defaults(handler=run)
