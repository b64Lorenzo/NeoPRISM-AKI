"""Preflight generated report targets; inputs and existing data must survive refusal."""

from collections.abc import Iterable
from pathlib import Path

from src.utils.patient_files import discover_csv_files


def discover_report_inputs(
    inputs: Iterable[str | Path], output_directory: str | Path
) -> list[Path]:
    """Return discovered CSV inputs after rejecting paths overlapping the report output directory."""
    output = Path(output_directory).resolve()
    sources = tuple(Path(item).resolve() for item in inputs)
    if any(source == output or output in source.parents for source in sources):
        raise ValueError("Explicit input overlaps the report output directory")
    return discover_csv_files(sources, output)


def validate_report_targets(
    targets: Iterable[str | Path], inputs: Iterable[Path]
) -> tuple[Path, ...]:
    """Return resolved output paths after rejecting symlinks, invalid file locations,
    duplicate targets and aliases of CSV inputs.
    """
    sources = tuple(inputs)
    checked: list[Path] = []
    for item in targets:
        raw = Path(item).absolute()
        if any(part.is_symlink() for part in (raw, *raw.parents)):
            raise ValueError("Report output paths cannot contain symbolic links")
        target = raw.resolve()
        if target.is_dir() or any(
            parent.exists() and not parent.is_dir() for parent in target.parents
        ):
            raise ValueError(
                "Report output requires a regular-file target and directory parents"
            )
        if target in checked or any(
            target.exists() and old.exists() and target.samefile(old) for old in checked
        ):
            raise ValueError("Report output paths overlap")
        if target in sources or any(
            target.exists() and target.samefile(source) for source in sources
        ):
            raise ValueError("Report output overlaps a CSV input")
        checked.append(target)
    return tuple(checked)
