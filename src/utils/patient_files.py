"""Discover CSV inputs and group the declared ref patient/export convention."""
from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

_EXCLUDED = {'.git', '.vs', '.venv', 'venv', '__pycache__'}
DEFAULT_GROUPING = 'ref'
GROUPING_POLICIES = (DEFAULT_GROUPING,)
_PATIENT_ID_PATTERN = r'[A-Za-z0-9-]+(?:_[A-Za-z0-9-]+)*'
_REF_PART_PATTERN = re.compile(
    rf'ref_(?P<patient_id>{_PATIENT_ID_PATTERN})_part_?(?P<part>[0-9]+)'
)
_REF_NUMERIC_PART_PATTERN = re.compile(
    rf'ref_(?P<patient_id>{_PATIENT_ID_PATTERN})_(?P<part>[0-9]+)'
)
_REF_PATIENT_PATTERN = re.compile(rf'ref_(?P<patient_id>{_PATIENT_ID_PATTERN})')


def discover_csv_files(inputs: Iterable[str | Path], output_dir: str | Path) -> list[Path]:
    """Find unique CSV inputs deterministically, excluding report and tooling trees."""
    output = Path(output_dir).resolve()
    found: set[Path] = set()
    for item in inputs:
        path = Path(item).resolve()
        if not path.exists():
            raise FileNotFoundError(f'Input path does not exist: {path}')
        if path.is_file():
            candidates = [path]
        elif path.is_dir():
            candidates = path.rglob('*')
        else:
            raise ValueError(f'Invalid input path: {path}')
        for candidate in candidates:
            if not candidate.is_file() or candidate.suffix.casefold() != '.csv':
                continue
            resolved = candidate.resolve()
            if resolved == output or output in resolved.parents:
                continue
            if any(part.casefold() in _EXCLUDED for part in resolved.parts):
                continue
            found.add(resolved)
    return sorted(found, key=lambda path: (str(path).casefold(), str(path)))


def parse_ref_filename(path: str | Path) -> tuple[str, str]:
    """Return a ref patient key and its optional file part.

    Patient IDs contain ASCII letters, digits, hyphens or internal underscores;
    their spelling is preserved. ``_partN``, ``_part_N`` and a final ``_N``
    mark a shard. Numeric suffixes use the preceding components as the patient
    ID; no sibling inference is used.
    """
    path = Path(path)
    if path.suffix.casefold() != '.csv':
        raise ValueError(f'Invalid patient filename: {path.name}. '
                         'Expected ref_<patient-id>[_<part>|_partN|_part_N].csv')
    part_match = _REF_PART_PATTERN.fullmatch(path.stem)
    if part_match is None:
        part_match = _REF_NUMERIC_PART_PATTERN.fullmatch(path.stem)
    if part_match is not None:
        part = part_match.group('part')
        if not re.fullmatch(r'[1-9][0-9]*', part):
            raise ValueError(f'Invalid patient filename: {path.name}. '
                             'File-part numbers must be positive and unpadded')
        return f"ref_{part_match.group('patient_id')}", part
    patient_match = _REF_PATIENT_PATTERN.fullmatch(path.stem)
    if patient_match is None:
        raise ValueError(f'Invalid patient filename: {path.name}. '
                         'Expected ref_<patient-id>[_<part>|_partN|_part_N].csv')
    return f"ref_{patient_match.group('patient_id')}", '0'


def patient_family(path: Path, sibling_stems: set[str] | None = None, *,
                   grouping: str = DEFAULT_GROUPING) -> tuple[str, str]:
    """Parse ref identity; the retained legacy sibling argument never changes it."""
    _validate_grouping(grouping)
    return parse_ref_filename(path)


def _validate_grouping(grouping: str) -> None:
    """Reject removed inference policies with an explicit configuration migration."""
    if grouping != DEFAULT_GROUPING:
        raise ValueError("Only 'ref' filename grouping is supported; configure file_grouping = ref")


def group_patient_files(files: Iterable[Path], *,
                        grouping: str = DEFAULT_GROUPING) -> list[tuple[Path, ...]]:
    """Group within each directory and sort numeric parts, allowing missing shards."""
    _validate_grouping(grouping)
    paths = sorted({Path(path).resolve() for path in files},
                   key=lambda path: (str(path).casefold(), str(path)))
    grouped: dict[tuple[Path, str], dict[int, Path]] = {}
    for path in paths:
        family, part = parse_ref_filename(path)
        parts = grouped.setdefault((path.parent, family), {})
        part_number = int(part)
        if part_number in parts:
            raise ValueError(f'Duplicate ref file part {part_number} for {family}')
        parts[part_number] = path
    return [tuple(members[part] for part in sorted(members)) for members in grouped.values()]
