"""Phase-aware, per-patient parameter extraction.

Supports parameters belonging to multiple clinical phases.
"""

from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from src.preprocessing.parameters.config import (
    EXTRACTION_SCOPES,
    ExtractionConfig,
    load_config,
)
from src.preprocessing.parameters.timeline import Timeline, build_timeline
from src.preprocessing.parameters.view_ownership import (
    assert_generated_path as _assert_generated_path,
)
from src.preprocessing.parameters.view_ownership import (
    prepare_view_outputs,
    reconcile_view_outputs,
)
from src.utils.csv_utils import PatientCsvReader
from src.utils.patient_files import (
    DEFAULT_GROUPING,
    discover_csv_files,
    group_patient_files,
    patient_family,
)

OUTPUT_FIELDS = [
    "time_minutes",
    "parameter_id",
    "value",
    "unit",
    "type",
    "source_field",
    "value_origin",
    "operation_id",
]

TRUE_VALUES = {"true", "yes", "1", "y"}
FALSE_VALUES = {"false", "no", "0", "n"}


def _normalise(value: object) -> str:
    return " ".join(str(value).strip().casefold().split())


def _parse_value(
    raw: str,
    kind: str,
) -> str | None:
    """Parse and validate a configured parameter value."""
    value = raw.strip()

    if kind in {"numeric", "timeseries"}:
        component = value.split("|", 1)[0].strip()
        component = component.replace(",", ".")

        try:
            number = float(component)
        except ValueError:
            return None

        if not math.isfinite(number):
            return None

        return format(number, ".12g")

    if kind == "bool":
        token = _normalise(value)

        if token in TRUE_VALUES:
            return "true"

        if token in FALSE_VALUES:
            return "false"

        return None

    if kind == "str":
        return value or None

    raise ValueError(f"Unsupported parameter type: {kind}")


def _timestamp(
    raw: str,
) -> tuple[float, str] | None:
    """Parse Unix seconds, milliseconds or ISO timestamps."""
    value = raw.strip()

    if not value:
        return None

    try:
        numeric = float(value)
    except ValueError:
        numeric = None

    if numeric is not None:
        if not math.isfinite(numeric):
            return None

        seconds = numeric / 1000.0 if abs(numeric) >= 100_000_000_000 else numeric

        try:
            dt = datetime.fromtimestamp(
                seconds,
                tz=timezone.utc,
            )
        except (
            OverflowError,
            OSError,
            ValueError,
        ):
            return None

        return (
            seconds,
            dt.isoformat().replace("+00:00", "Z"),
        )

    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    dt = dt.astimezone(timezone.utc)

    return (
        dt.timestamp(),
        dt.isoformat().replace("+00:00", "Z"),
    )


def _indexes(
    reader: PatientCsvReader,
    names: Iterable[str],
) -> list[int]:
    """Find configured columns, rejecting ambiguous duplicates."""
    result = []

    for name in names:
        positions = reader.columns.get(
            _normalise(name),
            [],
        )

        if len(positions) > 1:
            raise ValueError(f"Ambiguous duplicate source column: {name}")

        if positions:
            result.append(positions[0])

    return list(dict.fromkeys(result))


def _row_timestamp(
    row: list[str],
    indexes: list[int],
) -> tuple[float, str] | None:
    for index in indexes:
        if index >= len(row):
            continue

        parsed = _timestamp(row[index])

        if parsed is not None:
            return parsed

    return None


def _document_events(
    path: Path,
    config: ExtractionConfig,
) -> tuple[dict[str, list[float]], float | None]:
    """Read normalized event times without pooling source documents."""
    reader = PatientCsvReader(path)
    timestamp_indexes = _indexes(reader, config.timestamp_fields)
    definitions = {
        name: (
            _indexes(reader, boundary.fields),
            tuple(_normalise(phrase) for phrase in boundary.phrases if phrase.strip()),
        )
        for name, boundary in config.boundaries.items()
    }
    events: dict[str, list[float]] = {name: [] for name in config.boundaries}
    first_observation = None

    for row in reader.rows():
        stamp = _row_timestamp(row, timestamp_indexes)
        if stamp is not None:
            first_observation = (
                stamp[0]
                if first_observation is None
                else min(first_observation, stamp[0])
            )

        matched_roles = []
        for name, (indexes, phrases) in definitions.items():
            if any(
                index < len(row)
                and any(phrase in _normalise(row[index]) for phrase in phrases)
                for index in indexes
            ):
                matched_roles.append(name)

        if not matched_roles:
            continue
        if len(matched_roles) > 1:
            raise ValueError("An event matches multiple boundary roles")
        if stamp is None:
            raise ValueError("A recognized boundary event has an invalid or missing timestamp")
        events[matched_roles[0]].append(stamp[0])

    return events, first_observation


def _patient_timeline(
    paths: tuple[Path, ...],
    config: ExtractionConfig,
) -> Timeline:
    """Validate per-document admissions before combining operation markers."""
    documents = []
    first_observations = []
    for path in paths:
        events, first_observation = _document_events(path, config)
        documents.append(events)
        if first_observation is not None:
            first_observations.append(first_observation)
    return build_timeline(
        documents,
        admission_consistency=config.admission_consistency,
        first_observation=min(first_observations, default=None),
    )


def _safe_patient_id(value: str) -> str:
    """Validate patient ID for safe use as a filename."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        raise ValueError(f"Unsafe patient ID in filename: {value}")

    if value in {"", ".", ".."}:
        raise ValueError(f"Invalid patient ID: {value}")

    return value


def _patient_id(paths: tuple[Path, ...], *, grouping: str = DEFAULT_GROUPING) -> str:
    """Identify a family using the shared filename utility."""
    siblings = {path.stem for path in paths}

    families = {patient_family(path, siblings, grouping=grouping)[0] for path in paths}

    if len(families) != 1:
        raise ValueError(f"Inconsistent patient filename family: {paths}")

    return _safe_patient_id(next(iter(families)))


def _write_csv(
    path: Path,
    rows: list[dict[str, str]],
) -> None:
    if path.is_symlink():
        raise ValueError("Output file cannot be a symbolic link")

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=OUTPUT_FIELDS,
        )
        writer.writeheader()
        writer.writerows(rows)


def _write_table(
    path: Path,
    fields: list[str],
    rows: list[dict],
) -> None:
    if path.is_symlink():
        raise ValueError("Output file cannot be a symbolic link")

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
        )
        writer.writeheader()
        writer.writerows(rows)


def _elapsed_minutes(timestamp: float | None, origin: float | None) -> str:
    if timestamp is None or origin is None:
        return ""
    return format((timestamp - origin) / 60.0, ".12g")


def _view_roots(
    output: Path,
    patient_results: list[tuple[str, tuple[Path, ...], dict, Timeline, list[dict]]],
    config: ExtractionConfig,
) -> list[tuple[int | None, Path]]:
    views_root = output / "views"
    operation_root = views_root / "operations"
    current_operation_ids = (
        {
            operation.operation_id
            for _, _, _, timeline, _ in patient_results
            for operation in timeline.operations
        }
        if config.operation_mode == "independent"
        else set()
    )
    if config.operation_mode == "independent":
        return [
            (operation_id, operation_root / f"operation_{operation_id:03d}")
            for operation_id in sorted(current_operation_ids)
        ]
    return [(None, views_root / "combined")]


def _view_output_files(view_roots, patient_results) -> set[Path]:
    files = set()
    for selected_id, view_root in view_roots:
        files.update({view_root / "summary.csv", view_root / "operations.csv"})
        for patient_id, _, _, timeline, _ in patient_results:
            if selected_id is None or any(
                operation.operation_id == selected_id for operation in timeline.operations
            ):
                files.update(view_root / phase / f"{patient_id}.csv" for phase in EXTRACTION_SCOPES)
    return files


def _write_views(output, patient_results, config, view_roots) -> None:
    """Write preflighted analysis views while retaining canonical source files."""
    for selected_id, view_root in view_roots:
        _assert_generated_path(output, view_root)
        for phase in EXTRACTION_SCOPES:
            phase_root = view_root / phase
            _assert_generated_path(output, phase_root)
            phase_root.mkdir(parents=True, exist_ok=True)
        summary_rows = []
        operations_rows = []

        for patient_id, _, extracted, timeline, _ in patient_results:
            if selected_id is not None and not any(
                operation.operation_id == selected_id for operation in timeline.operations
            ):
                continue

            last_id = timeline.operations[-1].operation_id if timeline.operations else None
            selected = next(
                (operation for operation in timeline.operations if operation.operation_id == selected_id),
                None,
            ) if selected_id is not None else None
            view_rows = {}
            for phase in EXTRACTION_SCOPES:
                rows = extracted[phase]
                if phase == "preoperative":
                    selected_rows = list(rows)
                elif phase == "unphased":
                    selected_rows = [] if selected_id is not None else list(rows)
                elif selected_id is not None:
                    selected_rows = [
                        row for row in rows
                        if row.get("operation_id") == str(selected_id)
                    ]
                    if phase == "intraoperative" and selected is not None:
                        from src.preprocessing.parameters.derivation import (
                            DerivationContext,
                            get_derivation,
                        )

                        context = DerivationContext(
                            extracted,
                            {
                                "operation_start": selected.start,
                                "operation_end": selected.end,
                            },
                        )
                        for parameter in config.parameters:
                            if (
                                parameter.derive != "operation_duration"
                                or phase not in parameter.phases
                                or any(row["parameter_id"] == parameter.id for row in selected_rows)
                            ):
                                continue
                            value = get_derivation(parameter.derive)(context, parameter)
                            if value is not None:
                                selected_rows.append({
                                    "time_minutes": value.time_minutes,
                                    "parameter_id": parameter.id,
                                    "value": format(value.value, ".12g"),
                                    "unit": parameter.unit,
                                    "type": parameter.type,
                                    "source_field": value.source_field,
                                    "value_origin": value.origin,
                                    "operation_id": str(selected_id),
                                })
                        selected_rows.sort(
                            key=lambda row: (
                                float(row["time_minutes"])
                                if row["time_minutes"] else float("-inf"),
                                row["parameter_id"],
                                row["source_field"],
                            )
                        )
                    if phase == "postoperative" and config.postoperative_mode == "last" and selected_id != last_id:
                        selected_rows = []
                elif phase == "postoperative" and config.postoperative_mode == "last":
                    selected_rows = [
                        row for row in rows
                        if row.get("operation_id") == str(last_id)
                    ] if last_id is not None else []
                elif phase == "intraoperative":
                    selected_rows = list(rows)
                else:
                    selected_rows = [row for row in rows if row.get("operation_id")]
                view_rows[phase] = selected_rows
                output_path = view_root / phase / f"{patient_id}.csv"
                _assert_generated_path(output, output_path)
                _write_csv(output_path, selected_rows)

            operations = [selected] if selected is not None else list(timeline.operations)
            for operation in operations:
                operations_rows.append(
                    {
                        "patient_id": patient_id,
                        "operation_id": operation.operation_id,
                        "operation_start_minutes": _elapsed_minutes(operation.start, timeline.time_origin),
                        "operation_end_minutes": _elapsed_minutes(operation.end, timeline.time_origin),
                        "postoperative_end_minutes": _elapsed_minutes(operation.postoperative_end, timeline.time_origin),
                        "complete": "true" if operation.end is not None else "false",
                    }
                )

            summary_operation = selected or (timeline.operations[0] if timeline.operations else None)
            summary_rows.append(
                {
                    "patient_id": patient_id,
                    "time_origin_kind": timeline.time_origin_kind,
                    "admission_status": timeline.admission_status,
                    "operation_count": 1 if selected is not None else timeline.operation_count,
                    "original_operation_count": timeline.operation_count,
                    "selected_operation_id": selected_id if selected_id is not None else "",
                    "operation_mode": config.operation_mode,
                    "postoperative_mode": config.postoperative_mode,
                    "operation_start_minutes": _elapsed_minutes(
                        summary_operation.start if summary_operation is not None else None,
                        timeline.time_origin,
                    ),
                    "operation_end_minutes": _elapsed_minutes(
                        summary_operation.end if summary_operation is not None else None,
                        timeline.time_origin,
                    ),
                    "postoperative_end_minutes": _elapsed_minutes(
                        summary_operation.postoperative_end if summary_operation is not None else None,
                        timeline.time_origin,
                    ),
                    **{f"{phase}_rows": len(view_rows[phase]) for phase in EXTRACTION_SCOPES},
                }
            )

        summary_path = view_root / "summary.csv"
        _assert_generated_path(output, summary_path)
        _write_table(
            summary_path,
            [
                "patient_id", "time_origin_kind", "admission_status", "operation_count",
                "original_operation_count", "selected_operation_id", "operation_mode",
                "postoperative_mode", "operation_start_minutes", "operation_end_minutes",
                "postoperative_end_minutes", "preoperative_rows", "intraoperative_rows",
                "postoperative_rows", "unphased_rows",
            ],
            summary_rows,
        )
        operations_path = view_root / "operations.csv"
        _assert_generated_path(output, operations_path)
        _write_table(
            operations_path,
            [
                "patient_id", "operation_id", "operation_start_minutes",
                "operation_end_minutes", "postoperative_end_minutes", "complete",
            ],
            operations_rows,
        )


def extract_patient(
    paths: tuple[Path, ...],
    config: ExtractionConfig,
) -> tuple[
    dict[str, list[dict[str, str]]],
    Timeline,
    list[dict[str, str]],
]:
    """Extract measurements into the configured phases.

    A timed observation is assigned to exactly one phase.
    It is exported only if that phase is enabled for the
    parameter.
    """
    reader = PatientCsvReader(paths)

    timestamp_indexes = _indexes(
        reader,
        config.timestamp_fields,
    )

    timeline = _patient_timeline(paths, config)
    first_operation = timeline.operations[0] if timeline.operations else None

    selected: dict[str, list[int]] = {}
    manifest: list[dict[str, str]] = []

    for parameter in config.parameters:
        columns = _indexes(
            reader,
            parameter.source_fields,
        )

        selected[parameter.id] = columns

        if config.strict_columns and not columns and parameter.derive == "none":
            raise ValueError(f"Missing source columns for {parameter.id}")

        for phase in parameter.phases:
            manifest.append(
                {
                    "parameter_id": parameter.id,
                    "phase": phase,
                    "source_fields": ",".join(parameter.source_fields),
                    "matched_columns": str(len(columns)),
                    "status": (
                        "matched"
                        if columns
                        else (
                            "derivation_candidate"
                            if parameter.derive != "none"
                            else "column_missing"
                        )
                    ),
                }
            )

    extracted: dict[
        str,
        list[dict[str, str]],
    ] = {phase: [] for phase in EXTRACTION_SCOPES}

    for row in reader.rows():
        stamp = _row_timestamp(
            row,
            timestamp_indexes,
        )

        actual_phase = timeline.phase_at(stamp[0]) if stamp is not None else None

        for parameter in config.parameters:
            if parameter.phases == ("unphased",):
                target_phase = "unphased"
                timestamp_text = (
                    format((stamp[0] - timeline.time_origin) / 60.0, ".12g")
                    if parameter.timed and stamp is not None and timeline.time_origin is not None
                    else ""
                )
                operation_id = ""
            elif parameter.timed:
                if stamp is None or actual_phase is None or timeline.time_origin is None:
                    continue

                phase, operation_number = actual_phase
                if phase not in parameter.phases:
                    continue

                target_phase = phase
                timestamp_text = format(
                    (stamp[0] - timeline.time_origin) / 60.0, ".12g"
                )
                operation_id = str(operation_number) if operation_number is not None else ""

            else:
                # An untimed *parameter* may occur in timestamped CSV rows.
                # Do not use a known post-start observation as a pre-op
                # feature. Rows without a timestamp remain eligible for
                # explicit static demographics (and derivation).
                if (
                    stamp is not None
                    and first_operation is not None
                    and stamp[0] >= first_operation.start
                ):
                    continue
                target_phase = "preoperative"
                timestamp_text = ""
                operation_id = ""

            for index in selected[parameter.id]:
                if index >= len(row):
                    continue

                raw = row[index].strip()

                if _normalise(raw) in config.missing_tokens:
                    continue

                value = _parse_value(
                    raw,
                    parameter.type,
                )

                if value is None:
                    continue

                extracted[target_phase].append(
                    {
                        "time_minutes": timestamp_text,
                        "parameter_id": parameter.id,
                        "value": value,
                        "unit": parameter.unit,
                        "type": parameter.type,
                        "source_field": reader.headers[index],
                        "value_origin": "observed",
                        "operation_id": operation_id,
                    }
                )

    # Preserve raw Epic event strings as patient observations, with elapsed minutes.
    event_indexes = _indexes(reader, ("epic.EVENTS.EVENT", "epic.EVENT.name"))
    for row in reader.rows():
        stamp = _row_timestamp(row, timestamp_indexes)
        if stamp is None or timeline.time_origin is None:
            continue
        phase_result = timeline.phase_at(stamp[0])
        if phase_result is None:
            continue
        phase_name, operation_number = phase_result
        for index in event_indexes:
            raw = row[index].strip()
            if _normalise(raw) in config.missing_tokens:
                continue
            extracted[phase_name].append(
                {
                    "time_minutes": format(
                        (stamp[0] - timeline.time_origin) / 60.0, ".12g"
                    ),
                    "parameter_id": "epic_event",
                    "value": raw,
                    "unit": "",
                    "type": "str",
                    "source_field": reader.headers[index],
                    "value_origin": "observed",
                    "operation_id": (
                        str(operation_number) if operation_number is not None else ""
                    ),
                }
            )

    # Derived static features are calculated only from the current patient's
    # preoperative (or explicitly untimed) measurements. No cohort statistics,
    # no postoperative data, and no inferred values without both inputs.
    from src.preprocessing.parameters.derivation import derive_patient_parameters

    duration_minutes = None
    if timeline.operations and all(operation.end is not None for operation in timeline.operations):
        duration_minutes = sum(
            operation.end - operation.start
            for operation in timeline.operations
            if operation.end is not None
        ) / 60.0
    derivation_boundaries = {
        "operation_start": first_operation.start if first_operation is not None else None,
        "operation_end": first_operation.end if first_operation is not None else None,
        "postoperative_end": (
            first_operation.postoperative_end if first_operation is not None else None
        ),
        "operation_duration_minutes": duration_minutes,
    }
    derive_patient_parameters(extracted, config, derivation_boundaries)

    for phase in EXTRACTION_SCOPES:
        extracted[phase].sort(
            key=lambda item: (
                float(item["time_minutes"]) if item["time_minutes"] else float("-inf"),
                item["parameter_id"],
                item["source_field"],
            )
        )

    return extracted, timeline, manifest


def extract_parameters(
    inputs: Iterable[str | Path],
    output_dir: str | Path,
    config_path: str | Path,
) -> dict[str, int]:
    """Extract phase-specific measurements for each patient."""
    config = load_config(config_path)
    output = Path(output_dir).resolve()

    files = discover_csv_files(
        inputs,
        output,
    )

    if not files:
        raise ValueError("No input CSV files found")

    groups = group_patient_files(files, grouping=config.file_grouping)

    patient_results = []
    used_ids = set()
    for group in groups:
        paths = tuple(Path(path).resolve() for path in group)
        patient_id = _patient_id(paths, grouping=config.file_grouping)
        if patient_id in used_ids:
            raise ValueError(f"Duplicate patient ID across directories: {patient_id}")
        used_ids.add(patient_id)
        extracted, timeline, manifest = extract_patient(paths, config)
        patient_results.append((patient_id, paths, extracted, timeline, manifest))

    view_roots = _view_roots(output, patient_results, config)
    view_files = _view_output_files(view_roots, patient_results)
    owned_view_files = prepare_view_outputs(output, view_files)

    output.mkdir(parents=True, exist_ok=True)
    for phase in EXTRACTION_SCOPES:
        (output / phase).mkdir(parents=True, exist_ok=True)

    summary_rows = []
    manifest_rows = []
    total_readings = 0
    total_derived = 0
    event_summary_rows = []
    operations_rows = []

    for patient_id, paths, extracted, timeline, manifest in patient_results:

        for item in manifest:
            manifest_rows.append(
                {
                    "patient_id": patient_id,
                    **item,
                }
            )

        counts = {}

        for phase in EXTRACTION_SCOPES:
            rows = extracted[phase]
            counts[phase] = len(rows)
            total_readings += len(rows)
            total_derived += sum(
                row.get("value_origin", "") != "observed" for row in rows
            )

            _write_csv(
                output / phase / f"{patient_id}.csv",
                rows,
            )

        # Count every event string, even if operation boundaries are missing.
        event_reader = PatientCsvReader(paths)
        event_columns = _indexes(event_reader, ("epic.EVENTS.EVENT", "epic.EVENT.name"))
        event_counts: defaultdict[tuple[str, str], int] = defaultdict(int)
        for raw_row in event_reader.rows():
            for index in event_columns:
                raw_value = raw_row[index].strip()
                if _normalise(raw_value) not in config.missing_tokens:
                    event_counts[(event_reader.headers[index], raw_value)] += 1
        for (source_field, event_value), count in sorted(event_counts.items()):
            event_summary_rows.append(
                {
                    "patient_id": patient_id,
                    "source_field": source_field,
                    "event_value": event_value,
                    "occurrences": count,
                }
            )

        for operation in timeline.operations:
            operations_rows.append(
                {
                    "patient_id": patient_id,
                    "operation_id": operation.operation_id,
                    "operation_start_minutes": _elapsed_minutes(
                        operation.start, timeline.time_origin
                    ),
                    "operation_end_minutes": _elapsed_minutes(
                        operation.end, timeline.time_origin
                    ),
                    "postoperative_end_minutes": _elapsed_minutes(
                        operation.postoperative_end, timeline.time_origin
                    ),
                    "complete": "true" if operation.end is not None else "false",
                }
            )

        first_operation = timeline.operations[0] if timeline.operations else None
        summary_rows.append(
            {
                "patient_id": patient_id,
                "source_files": len(paths),
                "time_origin_kind": timeline.time_origin_kind,
                "admission_status": timeline.admission_status,
                "operation_count": timeline.operation_count,
                "operation_mode": config.operation_mode,
                "postoperative_mode": config.postoperative_mode,
                "operation_start_minutes": _elapsed_minutes(
                    first_operation.start if first_operation is not None else None,
                    timeline.time_origin,
                ),
                "operation_end_minutes": _elapsed_minutes(
                    first_operation.end if first_operation is not None else None,
                    timeline.time_origin,
                ),
                "postoperative_end_minutes": _elapsed_minutes(
                    first_operation.postoperative_end if first_operation is not None else None,
                    timeline.time_origin,
                ),
                "preoperative_rows": counts["preoperative"],
                "intraoperative_rows": counts["intraoperative"],
                "postoperative_rows": counts["postoperative"],
                "unphased_rows": counts["unphased"],
            }
        )

    _write_table(
        output / "patient_events_summary.csv",
        ["patient_id", "source_field", "event_value", "occurrences"],
        event_summary_rows,
    )

    _write_table(
        output / "summary.csv",
        [
            "patient_id",
            "source_files",
            "time_origin_kind",
            "admission_status",
            "operation_count",
            "operation_mode",
            "postoperative_mode",
            "operation_start_minutes",
            "operation_end_minutes",
            "postoperative_end_minutes",
            "preoperative_rows",
            "intraoperative_rows",
            "postoperative_rows",
            "unphased_rows",
        ],
        summary_rows,
    )

    _write_table(
        output / "operations.csv",
        [
            "patient_id",
            "operation_id",
            "operation_start_minutes",
            "operation_end_minutes",
            "postoperative_end_minutes",
            "complete",
        ],
        operations_rows,
    )

    _write_table(
        output / "manifest.csv",
        [
            "patient_id",
            "parameter_id",
            "phase",
            "source_fields",
            "matched_columns",
            "status",
        ],
        manifest_rows,
    )

    _write_views(output, patient_results, config, view_roots)
    reconcile_view_outputs(output, view_files, owned_view_files)

    return {
        "files": len(files),
        "patients": len(groups),
        "operations": sum(timeline.operation_count for _, _, _, timeline, _ in patient_results),
        "parameters": len(config.parameters),
        "parameter_phase_assignments": sum(
            len(parameter.phases) for parameter in config.parameters
        ),
        "readings": total_readings,
        "derived_readings": total_derived,
    }
