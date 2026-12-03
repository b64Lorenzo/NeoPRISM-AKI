"""Private, literal selected-field inventories, independent of clinical phases."""

from __future__ import annotations

import csv
import os
from codecs import getincrementaldecoder
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

from src.preprocessing.csv_header.inventory import _read_layout
from src.preprocessing.csv_header.publication import (
    discover_report_inputs,
    validate_report_targets,
)

FIELD_REPORTS = ("field_summary.csv", "field_values.csv", "field_observations.csv")


def write_field_reports(
    inputs: Iterable[str | Path],
    output_directory: str | Path,
    fields: Iterable[str],
    *,
    exclude_directory: str | Path | None = None,
) -> dict[str, int]:
    """Stream all selected cells; preserve strings and duplicate-column positions."""
    sources = tuple(Path(item).resolve() for item in inputs)
    selected = tuple(fields)
    if not selected or any(
        not isinstance(field, str) or not field.strip() for field in selected
    ):
        raise ValueError("Select at least one nonblank source field")
    if len(set(selected)) != len(selected):
        raise ValueError("Selected source fields must be unique")
    raw_output = Path(output_directory)
    output = raw_output.resolve()
    paths = discover_report_inputs(sources, exclude_directory or output)
    if not paths:
        raise ValueError("No CSV files found")
    targets = validate_report_targets(
        (raw_output / name for name in FIELD_REPORTS), paths
    )
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fields-", dir=output) as temporary:
        staged = Path(temporary)
        result = _stream_reports(sources, paths, staged, selected)
        validate_report_targets(targets, paths)
        for name, target in zip(FIELD_REPORTS, targets):
            os.replace(staged / name, target)
    return result


def _value_encoding(path: Path, header_encoding: str) -> str:
    if header_encoding == "cp1252":
        return header_encoding
    try:
        decoder = getincrementaldecoder("utf-8-sig")()
        with path.open("rb") as stream:
            while chunk := stream.read(65536):
                decoder.decode(chunk, final=False)
        decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return "cp1252"
    return "utf-8-sig"


def _stream_reports(
    sources: tuple[Path, ...],
    paths: list[Path],
    output: Path,
    selected: tuple[str, ...],
) -> dict[str, int]:
    counts: Counter[tuple[str, str]] = Counter()
    value_files: dict[tuple[str, str], set[Path]] = defaultdict(set)
    matching_files: dict[str, set[Path]] = defaultdict(set)
    columns: Counter[str] = Counter()
    observations: Counter[str] = Counter()
    unavailable: Counter[str] = Counter()
    total = 0
    with (output / "field_observations.csv").open(
        "w", encoding="utf8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "input",
                "file",
                "record",
                "column",
                "source_field",
                "value",
                "cell_present",
            ]
        )
        for path in paths:
            source_id, relative = next(
                (
                    index,
                    path.name
                    if source == path
                    else path.relative_to(source).as_posix(),
                )
                for index, source in enumerate(sources, 1)
                if source == path or path.is_relative_to(source)
            )
            headers, header_encoding, delimiter = _read_layout(path)
            positions = [
                (index, field)
                for index, field in enumerate(headers)
                if field in selected
            ]
            for _, field in positions:
                columns[field] += 1
                matching_files[field].add(path)
            if not positions:
                continue
            encoding = _value_encoding(path, header_encoding)
            with path.open(encoding=encoding, newline="") as incoming:
                reader = csv.reader(incoming, delimiter=delimiter, strict=True)
                if next(reader, []) != headers:
                    raise csv.Error(
                        "CSV header changed during selected-field inspection"
                    )
                for ordinal, row in enumerate(reader, 1):
                    for index, field in positions:
                        present = index < len(row)
                        value = row[index] if present else ""
                        writer.writerow(
                            [
                                source_id,
                                relative,
                                ordinal,
                                index + 1,
                                field,
                                value,
                                str(present).lower(),
                            ]
                        )
                        observations[field] += 1
                        total += 1
                        if present:
                            counts[field, value] += 1
                            value_files[field, value].add(path)
                        else:
                            unavailable[field] += 1
    with (output / "field_values.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_field", "value", "occurrences", "csv_files"])
        for field in selected:
            for key in sorted(
                (key for key in counts if key[0] == field),
                key=lambda key: (-counts[key], key[1]),
            ):
                writer.writerow([field, key[1], counts[key], len(value_files[key])])
    with (output / "field_summary.csv").open(
        "w", encoding="utf8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "source_field",
                "files_with_field",
                "files_without_field",
                "columns",
                "observations",
                "empty_cells",
                "unavailable_cells",
                "distinct_values",
            ]
        )
        for field in selected:
            writer.writerow(
                [
                    field,
                    len(matching_files[field]),
                    len(paths) - len(matching_files[field]),
                    columns[field],
                    observations[field],
                    counts[field, ""],
                    unavailable[field],
                    sum(key[0] == field for key in counts),
                ]
            )
    return {
        "files": len(paths),
        "selected_fields": len(selected),
        "observations": total,
    }
