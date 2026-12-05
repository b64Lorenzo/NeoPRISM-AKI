"""Own only explicitly recorded, unchanged extraction-view files.

Unmarked legacy views are not adopted: move them aside and regenerate, or use a
new output directory. This preflight is not a cross-process filesystem lock.
"""

import hashlib
import json
import re
from pathlib import Path

from src.preprocessing.parameters.config import EXTRACTION_SCOPES

MANIFEST_NAME = ".generated-views.json"
_OWNERSHIP_ERROR = (
    "Unowned or modified extraction view artifacts. Move existing views aside "
    "and regenerate, or select a new output directory."
)


def assert_generated_path(output: Path, path: Path) -> None:
    """Reject symlink traversal and paths resolving outside the output root."""
    try:
        relative = path.relative_to(output)
    except ValueError as error:
        raise ValueError("Generated view path is outside the output directory") from error
    current = output
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError("Generated view paths cannot be symbolic links")
    try:
        resolved_relative = path.resolve().relative_to(output.resolve())
    except ValueError as error:
        raise ValueError("Generated view path resolves outside the output directory") from error
    if not resolved_relative.parts:
        raise ValueError("Generated view path cannot be the output directory")


def _allowed_file(name: str) -> bool:
    """Return whether a manifest-relative path matches the generated-view filename schema."""
    parts = name.split("/")
    if parts[0] == "combined":
        tail = parts[1:]
    elif len(parts) >= 3 and parts[0] == "operations":
        match = re.fullmatch(r"operation_([0-9]{3,})", parts[1])
        if match is None or int(match[1]) < 1 or parts[1] != f"operation_{int(match[1]):03d}":
            return False
        tail = parts[2:]
    else:
        return False
    if tail in (["summary.csv"], ["operations.csv"]):
        return True
    return (
        len(tail) == 2
        and tail[0] in EXTRACTION_SCOPES
        and re.fullmatch(r"[A-Za-z0-9_.-]+\.csv", tail[1]) is not None
        and tail[1][:-4] not in {".", ".."}
    )


def _directories(names):
    """Return every non-root parent directory needed by the supplied relative paths."""
    return {
        parent for name in names for parent in Path(name).parents
        if parent != Path(".")
    }


def _digest(path):
    """Return the SHA-256 hexadecimal digest of a file's bytes."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _unique_object(pairs):
    """Build a JSON object from key/value pairs and reject duplicate keys."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(_OWNERSHIP_ERROR)
        result[key] = value
    return result


def prepare_view_outputs(output: Path, files: set[Path]) -> dict[str, str]:
    """Validate all existing view artifacts before canonical publication starts."""
    views = output / "views"
    manifest = views / MANIFEST_NAME
    for path in {views, views / "operations", manifest, *files}:
        assert_generated_path(output, path)
    if views.exists() and not views.is_dir():
        raise ValueError(_OWNERSHIP_ERROR)
    owned = {}
    if manifest.exists():
        try:
            record = json.loads(manifest.read_text(encoding="utf8"), object_pairs_hook=_unique_object)
            if (not isinstance(record, dict) or set(record) != {"schema_version", "files"}
                    or type(record["schema_version"]) is not int or record["schema_version"] != 1
                    or not isinstance(record["files"], dict)):
                raise ValueError(_OWNERSHIP_ERROR)
            owned = record["files"]
            for name, digest in owned.items():
                if (not _allowed_file(name) or not isinstance(digest, str)
                        or re.fullmatch(r"[0-9a-f]{64}", digest) is None):
                    raise ValueError(_OWNERSHIP_ERROR)
        except (OSError, ValueError, UnicodeError) as error:
            raise ValueError(_OWNERSHIP_ERROR) from error
    expected = {path.relative_to(views).as_posix() for path in files}
    allowed_directories = _directories(set(owned) | expected) | {Path("operations")}
    for name in owned:
        assert_generated_path(output, views / name)
    for path in views.rglob("*"):
        assert_generated_path(output, path)
        relative = path.relative_to(views)
        if path.is_dir():
            if relative not in allowed_directories:
                raise ValueError(_OWNERSHIP_ERROR)
        elif path != manifest:
            name = relative.as_posix()
            if not path.is_file() or name not in owned or _digest(path) != owned[name]:
                raise ValueError(_OWNERSHIP_ERROR)
    return owned


def reconcile_view_outputs(output: Path, files: set[Path], owned: dict[str, str]) -> None:
    """Unlink only recorded stale files, then remove only their empty directories."""
    views = output / "views"
    expected = {path.relative_to(views).as_posix() for path in files}
    for name in sorted(set(owned) - expected):
        path = views / name
        assert_generated_path(output, path)
        if path.exists():
            if not path.is_file() or _digest(path) != owned[name]:
                raise ValueError(_OWNERSHIP_ERROR)
            path.unlink()
    stale_directories = _directories(owned) - _directories(expected)
    for relative in sorted(stale_directories, key=lambda path: (-len(path.parts), path.as_posix())):
        path = views / relative
        assert_generated_path(output, path)
        if path.exists():
            path.rmdir()
    digests = {}
    for name in sorted(expected):
        path = views / name
        assert_generated_path(output, path)
        digests[name] = _digest(path)
    manifest = views / MANIFEST_NAME
    assert_generated_path(output, manifest)
    views.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps({"schema_version": 1, "files": digests}, indent=2) + "\n",
        encoding="utf8",
    )
