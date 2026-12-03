
"""Discover CSV files and identify patient file families."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

_EXCLUDED = {
    ".git", ".vs", ".venv", "venv", "__pycache__",
}

_NUMBERED_PART = re.compile(r"^(.+)_([1-9][0-9]?)$")
_EXPLICIT_PART = re.compile(r"^(.+)_part_?(0*[1-9][0-9]*)$")


def discover_csv_files(
    inputs: Iterable[str | Path],
    output_dir: str | Path,
) -> list[Path]:
    """Discover CSV files, excluding the report directory."""
    output = Path(output_dir).resolve()
    found: set[Path] = set()

    for item in inputs:
        path = Path(item).resolve()

        if not path.exists():
            raise FileNotFoundError(
                f"Input path does not exist: {path}"
            )

        if path.is_file():
            candidates = [path]
        elif path.is_dir():
            candidates = path.rglob("*")
        else:
            raise ValueError(f"Invalid input path: {path}")

        for candidate in candidates:
            if not candidate.is_file():
                continue

            if candidate.suffix.casefold() != ".csv":
                continue

            resolved = candidate.resolve()

            if resolved == output or output in resolved.parents:
                continue

            if any(
                part.casefold() in _EXCLUDED
                for part in resolved.parts
            ):
                continue

            found.add(resolved)

    return sorted(
        found,
        key=lambda path: (str(path).casefold(), str(path)),
    )


def patient_family(
    path: Path,
    sibling_stems: set[str] | None = None,
    *,
    grouping: str = "conservative",
) -> tuple[str, str]:
    """Identify a family, recognizing explicit _partN and _part_N suffixes.

    Explicit part numbers are positive ASCII decimals. Their literal
    padding and the family stem are preserved; siblings are not required.
    With siblings, an explicit shard reserves its literal base. Nested
    chains are claimed from the innermost shard outward in one pass;
    a reserved base is not reused as a shard of another family.

    Bare numeric suffixes stay literal in conservative mode. In numbered
    mode, an unpadded _1 through _99 suffix is a part only when its base
    exists or at least two unreserved numbered siblings share that base.
    Siblings must come from the same directory.
    """
    _validate_grouping(grouping)
    stem = path.stem
    explicit_bases = _explicit_family_bases(sibling_stems or set())

    if stem in explicit_bases:
        return stem, ""

    explicit = _EXPLICIT_PART.fullmatch(stem)

    if explicit is not None:
        return explicit.group(1), explicit.group(2)

    if grouping == "conservative" or sibling_stems is None:
        return stem, ""

    match = _NUMBERED_PART.fullmatch(stem)

    if match is None:
        return stem, ""

    base, part = match.groups()
    numbered_parts = {
        candidate.group(2)
        for sibling in sibling_stems
        if (
            candidate := _NUMBERED_PART.fullmatch(sibling)
        ) is not None
        and candidate.group(1) == base
        and sibling not in explicit_bases
    }

    if base not in sibling_stems and len(numbered_parts) < 2:
        return stem, ""

    return base, part


def _explicit_family_bases(stems: set[str]) -> set[str]:
    """Reserve bases longest-first so nested families remain disjoint."""
    bases: set[str] = set()

    for stem in sorted(stems, key=len, reverse=True):
        if stem in bases:
            continue
        match = _EXPLICIT_PART.fullmatch(stem)
        if match is not None:
            bases.add(match.group(1))

    return bases


def _validate_grouping(grouping: str) -> None:
    if grouping not in ("conservative", "numbered"):
        raise ValueError("grouping must be 'conservative' or 'numbered'")


def group_patient_files(
    files: Iterable[Path],
    *,
    grouping: str = "conservative",
) -> list[tuple[Path, ...]]:
    """Group files into patient families within each directory."""
    _validate_grouping(grouping)
    paths = sorted(
        (Path(path).resolve() for path in files),
        key=lambda path: (str(path).casefold(), str(path)),
    )

    stems_by_parent: dict[Path, set[str]] = {}

    for path in paths:
        stems_by_parent.setdefault(
            path.parent, set()
        ).add(path.stem)

    grouped: dict[tuple[Path, str], list[Path]] = {}

    for path in paths:
        family, _ = patient_family(
            path,
            stems_by_parent[path.parent],
            grouping=grouping,
        )

        grouped.setdefault(
            (path.parent, family), []
        ).append(path)

    return [
        tuple(members)
        for members in grouped.values()
    ]
