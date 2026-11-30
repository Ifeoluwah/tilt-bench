"""Package-level checks: version consistency (release.yml relies on it) and project names."""

import os
import tomllib
from pathlib import Path

import tilt_bench
from tilt_bench import config

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_version_matches_pyproject() -> None:
    assert tilt_bench.__version__ == PYPROJECT["project"]["version"]


def test_project_names() -> None:
    assert PYPROJECT["project"]["name"] == config.PROJECT_NAME == "tilt-bench"
    assert PYPROJECT["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["tilt_bench"]
    assert config.MODAL_APP_NAME == config.MODAL_VOLUME_NAME == config.HF_DATASET_NAME == "tilt-bench"


def test_modal_app_default_name() -> None:
    import modal_app

    if "TILT_BENCH_APP" not in os.environ:
        assert modal_app.APP_NAME == config.MODAL_APP_NAME
