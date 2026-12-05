"""Private, literal selected-field inventories, independent of clinical phases."""

from __future__ import annotations

import csv
import json
import os
import re
from hashlib import sha256
from html import escape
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

from src.utils.patient_files import group_patient_files

FIELD_REPORTS = ("field_summary.csv", "field_values.csv", "field_observations.csv")


_SAFE_FIELD_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}")


def _selected_fields(fields: Iterable[str]) -> tuple[str, ...]:
    """Materialize exact source headers as a tuple; reject empty, blank or duplicate
    selections.
    """
    selected = tuple(fields)
    if not selected or any(
        not isinstance(field, str) or not field.strip() for field in selected
    ):
        raise ValueError("Select at least one nonblank source field")
    if len(set(selected)) != len(selected):
        raise ValueError("Selected source fields must be unique")
    return selected


def field_markdown_names(fields: Iterable[str]) -> dict[str, str]:
    """Return safe Markdown report basenames for arbitrary exact headers."""
    selected = _selected_fields(fields)
    folded = Counter(field.casefold() for field in selected)
    names = {}
    for field in selected:
        if _SAFE_FIELD_NAME.fullmatch(field) and folded[field.casefold()] == 1:
            stem = field
        else:
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", field).strip("._-")[:80]
            digest = sha256(field.encode("utf-8")).hexdigest()[:20]
            stem = f"{slug or 'value'}~{digest}"
        names[field] = f"field_{stem}_summary.md"
    if len({name.casefold() for name in names.values()}) != len(names):
        raise ValueError("Selected fields produce conflicting report filenames")
    return names


def field_report_names(fields: Iterable[str]) -> tuple[str, ...]:
    """Return fixed CSV and per-field Markdown basenames required for the selected headers."""
    return (*FIELD_REPORTS, *field_markdown_names(fields).values())


def _literal_md(value: str) -> str:
    """Quote literal values and escape control characters and Markdown syntax."""
    quoted = json.dumps(value, ensure_ascii=False)
    safe = escape(quoted, quote=False)
    return re.sub(r"([\\`*_|~\[\]])", r"\\\1", safe)


def _write_markdown_reports(
    output: Path,
    selected: tuple[str, ...],
    file_count: int,
    counts: Counter[tuple[str, str]],
    value_files: dict[tuple[str, str], set[Path]],
    matching_files: dict[str, set[Path]],
    columns: Counter[str],
    observations: Counter[str],
    unavailable: Counter[str],
) -> None:
    """Write private per-field Markdown inventories from exact-value counts, file
    coverage and unavailable-cell totals.
    """
    for field, name in field_markdown_names(selected).items():
        keys = sorted(
            (key for key in counts if key[0] == field),
            key=lambda key: (-counts[key], key[1]),
        )
        empty = counts[field, ""]
        absent = unavailable[field]
        present = observations[field] - absent
        lines = [
            "# Selected field values summary",
            "",
            f"Source field: {_literal_md(field)}",
            "",
            "**Private report:** raw source values may contain sensitive information.",
            "",
            "## Overview",
            "",
            "| Metric | Count |",
            "|---|---:|",
            f"| CSV files scanned | {file_count} |",
            f"| CSV files with field | {len(matching_files[field])} |",
            f"| CSV files without field | {file_count - len(matching_files[field])} |",
            f"| Matching column positions | {columns[field]} |",
            f"| Cell observations | {observations[field]} |",
            f"| Present cells | {present} |",
            f"| Nonempty cells | {present - empty} |",
            f"| Empty cells | {empty} |",
            f"| Unavailable cells (short rows) | {absent} |",
            f"| Distinct present values (including empty) | {len(keys)} |",
            f"| Distinct nonempty values | {sum(key[1] != '' for key in keys)} |",
            "",
            "## All distinct values",
            "",
            "Values are quoted; line breaks and control characters are escaped. "
            "Missing-value tokens are retained literally. Counts refer to cells "
            "and distinct CSV files, not unique patients. Shares use present cells "
            "as the denominator, including empty strings.",
            "",
            "| Exact value | Occurrences | CSV files | Share of present cells |",
            "|---|---:|---:|---:|",
        ]
        for key in keys:
            count = counts[key]
            share = f"{100 * count / present:.2f}%" if present else "—"
            lines.append(
                f"| {_literal_md(key[1])} | {count} | {len(value_files[key])} | {share} |"
            )
        if not keys:
            lines.append("| No present values found | 0 | 0 | — |")
        (output / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_field_reports(
    inputs: Iterable[str | Path],
    output_directory: str | Path,
    fields: Iterable[str],
    *,
    exclude_directory: str | Path | None = None,
    grouping: str | None = None,
) -> dict[str, int]:
    """Write literal selected-cell CSV/Markdown inventories and return scanned-file, selected-field and cell counts."""
    sources = tuple(Path(item).resolve() for item in inputs)
    selected = _selected_fields(fields)
    report_names = field_report_names(selected)
    raw_output = Path(output_directory)
    output = raw_output.resolve()
    paths = discover_report_inputs(sources, exclude_directory or output)
    if not paths:
        raise ValueError("No CSV files found")
    if grouping is not None:
        groups = group_patient_files(paths, grouping=grouping)
        if grouping == "ref":
            paths = [path for group in groups for path in group]
    targets = validate_report_targets(
        (raw_output / name for name in report_names), paths
    )
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fields-", dir=output) as temporary:
        staged = Path(temporary)
        result = _stream_reports(sources, paths, staged, selected)
        validate_report_targets(targets, paths)
        for name, target in zip(report_names, targets):
            os.replace(staged / name, target)
    return result


def _value_encoding(path: Path, header_encoding: str) -> str:
    """Validate UTF-8 across the whole file, falling back to cp1252 when header
    detection did not establish it already.
    """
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
    """Stream selected literal cells into observation, value, summary and Markdown
    reports; return file, field and observation counts.
    """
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
    _write_markdown_reports(
        output, selected, len(paths), counts, value_files, matching_files,
        columns, observations, unavailable,
    )
    return {
        "files": len(paths),
        "selected_fields": len(selected),
        "observations": total,
    }
