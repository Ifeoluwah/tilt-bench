"""Package-level checks: version consistency (release.yml relies on it)."""

import tomllib
from pathlib import Path

import agentdojo_kit

ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_pyproject() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert agentdojo_kit.__version__ == pyproject["project"]["version"]
