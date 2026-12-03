"""Protect the import namespace used by the CLI and saved-model code."""

import fnmatch
import tomllib
from pathlib import Path


def test_build_keeps_public_src_import_namespace():
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf8"))
    assert (
        config.get("build-system", {}).get("build-backend") == "setuptools.build_meta"
    )
    settings = config["tool"]["setuptools"]
    discovery = settings["packages"]["find"]
    assert discovery["where"] == ["."]
    assert discovery["namespaces"] is True
    assert settings["include-package-data"] is False

    def included(name):
        return any(
            fnmatch.fnmatchcase(name, pattern) for pattern in discovery["include"]
        ) and not any(
            fnmatch.fnmatchcase(name, pattern) for pattern in discovery["exclude"]
        )

    for name in ("src", "src.models.evaluation", "src.preprocessing.plotting"):
        assert included(name)
    for name in (
        "src.tests",
        "src.tests.fixtures",
        "src.models.rosenblatt_perceptron.tests",
    ):
        assert not included(name)
