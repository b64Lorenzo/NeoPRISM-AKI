
"""Discover CSV files and identify patient file families."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

_EXCLUDED = {
    ".git", ".vs", ".venv", "venv", "__pycache__",
}

DEFAULT_GROUPING = "ref"
GROUPING_POLICIES = ("ref", "conservative", "numbered")

_REF_PATTERN = re.compile(
    r"ref_(?P<patient_id>[A-Za-z0-9-]+)"
    r"(?:_(?P<part>[1-9][0-9]*))?"
)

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


def parse_ref_filename(path: str | Path) -> tuple[str, str]:
    """Parse ref_<patient-id>[_<file-part>].csv.

    IDs contain ASCII letters, digits or hyphens; their spelling is
    preserved. The base file is part "0"; explicit parts are positive
    ASCII integers without leading zeros. Siblings are not required.
    """
    path = Path(path)
    match = _REF_PATTERN.fullmatch(path.stem)
    if match is None or path.suffix.casefold() != ".csv":
        raise ValueError(
            f"Invalid patient filename: {path.name}. "
            "Expected ref_<patient-id>[_<file-part>].csv"
        )
    return f"ref_{match.group('patient_id')}", match.group("part") or "0"


def patient_family(
    path: Path,
    sibling_stems: set[str] | None = None,
    *,
    grouping: str = DEFAULT_GROUPING,
) -> tuple[str, str]:
    """Identify a filename family and part.

    The default ref policy uses parse_ref_filename without sibling checks.
    Legacy policies recognize explicit _partN and _part_N suffixes.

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
    path = Path(path)
    if grouping == "ref":
        return parse_ref_filename(path)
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
    if grouping not in GROUPING_POLICIES:
        raise ValueError(f"grouping must be one of {GROUPING_POLICIES}")


def group_patient_files(
    files: Iterable[Path],
    *,
    grouping: str = DEFAULT_GROUPING,
) -> list[tuple[Path, ...]]:
    """Group files within each directory; ref parts are ordered numerically.

    Missing base and intermediate parts are permitted.
    """
    _validate_grouping(grouping)
    paths = sorted(
        {Path(path).resolve() for path in files},
        key=lambda path: (str(path).casefold(), str(path)),
    )

    stems_by_parent: dict[Path, set[str]] = {}

    if grouping != "ref":
        for path in paths:
            stems_by_parent.setdefault(
                path.parent, set()
            ).add(path.stem)

    grouped: dict[tuple[Path, str], list[Path]] = {}

    for path in paths:
        family, _ = patient_family(
            path,
            stems_by_parent.get(path.parent),
            grouping=grouping,
        )

        grouped.setdefault(
            (path.parent, family), []
        ).append(path)

    if grouping == "ref":
        for members in grouped.values():
            members.sort(key=lambda path: int(parse_ref_filename(path)[1]))

    return [
        tuple(members)
        for members in grouped.values()
    ]
