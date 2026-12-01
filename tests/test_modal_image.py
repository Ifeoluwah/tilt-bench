"""The Modal image installs exactly what uv.lock pins (torch: same version, CUDA build); cost estimates; the Modal
app imports with `modal` alone and honours its env overrides; the workflow files keep their contract."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from tilt_bench import config, lockfile
from tilt_bench.estimate import estimate, gpu_price

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"

EXPORT_SAMPLE = """\
accelerate==1.16.0
    # via tilt-bench
colorama==0.4.6 ; sys_platform == 'win32'
    # via tqdm
torch==2.15.0 ; sys_platform == 'darwin'
torch==2.15.0+cpu ; sys_platform != 'darwin'
transformers==4.57.6
"""


# ------------------------------------------------------------------ requirements from the lock


def test_image_requirements_from_an_export() -> None:
    assert lockfile.parse_export(EXPORT_SAMPLE) == [
        ("accelerate", "1.16.0", None),
        ("colorama", "0.4.6", "sys_platform == 'win32'"),
        ("torch", "2.15.0", "sys_platform == 'darwin'"),
        ("torch", "2.15.0+cpu", "sys_platform != 'darwin'"),
        ("transformers", "4.57.6", None),
    ]
    assert lockfile.image_requirements(EXPORT_SAMPLE).splitlines() == [
        "accelerate==1.16.0",
        "colorama==0.4.6 ; sys_platform == 'win32'",
        "torch==2.15.0 ; sys_platform == 'darwin'",
        "torch==2.15.0 ; sys_platform != 'darwin'",  # the CUDA build of the same version
        "transformers==4.57.6",
    ]
    with pytest.raises(ValueError, match="unexpected line"):
        lockfile.parse_export("torch>=2\n")


def test_lockfile_main(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "export.txt"
    f.write_text(EXPORT_SAMPLE, encoding="utf-8")
    lockfile.main(["lockfile.py", str(f)])
    assert capsys.readouterr().out == lockfile.image_requirements(EXPORT_SAMPLE)


def test_the_lock_pins_what_config_says() -> None:
    locked = lockfile.locked_versions(ROOT / "uv.lock")
    assert locked["transformers"] == [config.TRANSFORMERS_VERSION]
    assert locked["agentdojo"] == [config.AGENTDOJO_VERSION]
    assert {v.split("+")[0] for v in locked["torch"]} == {v.split("+")[0] for v in locked["torch"][:1]}  # one version


def test_image_matches_the_lock() -> None:
    """The image's requirements are `uv export` of uv.lock, unchanged except torch's +cpu label."""
    uv = shutil.which("uv")
    if uv is None:  # pragma: no cover  # CI and dev machines have uv (the project is managed with it)
        pytest.fail("uv not found: it is needed to check the image against uv.lock")
    export = subprocess.run([uv, *lockfile.EXPORT_ARGS], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    exported = lockfile.parse_export(export)
    image = lockfile.parse_export(lockfile.image_requirements(export))
    assert len(image) == len(exported) > 50
    for (name, version, marker), (iname, iversion, imarker) in zip(exported, image, strict=True):
        assert (iname, imarker) == (name, marker)
        assert iversion == version.replace("+cpu", "")
    pins = {name: version for name, version, marker in image if marker in (None, "sys_platform != 'darwin'")}
    assert pins["transformers"] == config.TRANSFORMERS_VERSION
    assert pins["agentdojo"] == config.AGENTDOJO_VERSION
    torch_locked = {v.split("+")[0] for v in lockfile.locked_versions(ROOT / "uv.lock")["torch"]}
    assert {pins["torch"]} == torch_locked
    assert "+cpu" not in lockfile.image_requirements(export)
    assert "modal" not in pins
    assert "pytest" not in pins


def test_image_build_uses_the_lock() -> None:
    cmds = lockfile.build_commands("/build")
    assert cmds[0] == "cd /build && uv " + " ".join(lockfile.EXPORT_ARGS) + " -o export.txt"
    assert "--frozen" in lockfile.EXPORT_ARGS
    assert "--no-dev" in lockfile.EXPORT_ARGS
    assert "lockfile.py export.txt > requirements.txt" in cmds[1]
    assert cmds[2].endswith("-r requirements.txt")
    source = (ROOT / "modal_app.py").read_text(encoding="utf-8")
    assert '"uv.lock"' in source
    assert "lockfile.build_commands(BUILD)" in source
    assert 'pip_install(f"uv=={lockfile.UV_VERSION}")' in source
    assert "pip_install(" not in source.replace('pip_install(f"uv=={lockfile.UV_VERSION}")', "")  # no hand pins


# ------------------------------------------------------------------ estimates


def test_estimate() -> None:
    e = estimate("base", 3420, 8, gpu="H200", price_per_hour=4.54)
    startup = 8 * config.EST_STARTUP_MINUTES / 60
    assert e.gpu_hours == pytest.approx((3420 * 25 / 3600 + startup, 3420 * 45 / 3600 + startup))
    assert e.cost == pytest.approx(tuple(h * 4.54 * 1.2 for h in e.gpu_hours))
    assert e.wall_hours == pytest.approx(tuple(h / 8 for h in e.gpu_hours))
    text = e.text()
    assert "base: 3420 episodes on 8 x H200" in text
    assert "$4.54/h + 20%" in text
    small = estimate("pilot", 5, 8, gpu="H200", price_per_hour=4.54)
    assert small.containers == 5  # never more containers than episodes
    unknown = estimate("x", 10, 1, gpu="B200", price_per_hour=None)
    assert unknown.cost is None
    assert "TILT_BENCH_GPU_PRICE" in unknown.text()
    check = estimate("check", 0, 1, gpu="H200", price_per_hour=4.54)
    assert check.containers == 1
    assert check.gpu_hours[0] == pytest.approx(config.EST_STARTUP_MINUTES / 60)
    assert estimate("none", 0, 0, gpu="H200", price_per_hour=4.54).gpu_hours == (0.0, 0.0)


def test_gpu_price() -> None:
    assert gpu_price("H200") == 4.54
    assert gpu_price("B200") is None
    assert gpu_price("B200", "6.25") == 6.25


# ------------------------------------------------------------------ modal_app


def run_python(code: str, **env: str) -> str:
    environ = {k: v for k, v in os.environ.items() if not k.startswith("TILT_BENCH_")}
    environ.update(env)
    return subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=environ, capture_output=True, text=True, check=True
    ).stdout


def test_modal_app_imports_with_modal_alone() -> None:
    out = run_python(
        "import sys, modal_app\n"
        "print(sorted(m for m in ('agentdojo', 'pandas', 'torch', 'numpy', 'transformers', 'sklearn', 'yaml')"
        " if m in sys.modules))"
    )
    assert out.strip() == "[]"


def test_modal_app_env_overrides() -> None:
    code = "import modal_app as m; print(m.APP_NAME, m.VOLUME_NAME, m.GPU, m.MAX_CONTAINERS, m.GPU_PRICE, m.HF_SECRET)"
    assert run_python(code).split() == ["tilt-bench", "tilt-bench", "H200", "8", "4.54", "huggingface"]
    out = run_python(
        code,
        TILT_BENCH_APP="a",
        TILT_BENCH_VOLUME="v",
        TILT_BENCH_GPU="A100-80GB",
        TILT_BENCH_MAX_CONTAINERS="3",
        TILT_BENCH_GPU_PRICE="2.5",
        TILT_BENCH_HF_SECRET="hf",
    )
    assert out.split() == ["a", "v", "A100-80GB", "3", "2.5", "hf"]
    assert run_python(code, TILT_BENCH_GPU="B200").split()[4] == "None"  # unknown price: the estimate says so


def test_modal_app_entrypoints_and_functions() -> None:
    import modal

    import modal_app

    for name in (
        "setup",
        "pilot",
        "plan",
        "run",
        "report",
        "vectors",
        "calibrate",
        "grid",
        "fulltrace",
        "probes",
        "push",
    ):
        assert type(getattr(modal_app, name)).__name__ == "LocalEntrypoint", name
    for name in (
        "download_model",
        "check_environment",
        "prepare_plan",
        "count_episodes",
        "run_shard",
        "grid_shard",
        "make_report",
        "make_vectors",
        "make_probes",
        "make_grid_report",
        "push_dataset",
    ):
        assert isinstance(getattr(modal_app, name), modal.Function), name


def test_confirm(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import modal_app

    est = estimate("grid main", 6200, 8, gpu="H200", price_per_hour=4.54)
    assert not modal_app.confirm(est, yes=True, dry_run=True)
    assert "dry run" in capsys.readouterr().out
    assert modal_app.confirm(est, yes=True, dry_run=False)
    assert not modal_app.confirm(estimate("x", 0, 8, gpu="H200", price_per_hour=1.0), yes=True, dry_run=False)
    assert modal_app.confirm(
        estimate("x", 0, 1, gpu="H200", price_per_hour=1.0), yes=True, dry_run=False, needs_episodes=False
    )

    class Stdin:
        def __init__(self, tty: bool) -> None:
            self.tty = tty

        def isatty(self) -> bool:
            return self.tty

    monkeypatch.setattr(sys, "stdin", Stdin(False))
    assert not modal_app.confirm(est, yes=False, dry_run=False)
    assert "--yes" in capsys.readouterr().out
    monkeypatch.setattr(sys, "stdin", Stdin(True))
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert modal_app.confirm(est, yes=False, dry_run=False)
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert not modal_app.confirm(est, yes=False, dry_run=False)
    text = modal_app._gpu_estimate("grid main", {"episodes": 6200, "remaining": 100, "cells": ["baseline"]}, 8).text()
    assert "6200 episodes, 100 not run yet; cells: baseline" in text


# ------------------------------------------------------------------ workflows


def load(name: str) -> Any:
    doc = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    doc["on"] = doc.pop(True, doc.get("on"))  # YAML 1.1 reads the key `on` as True
    return doc


def test_pilot_workflow() -> None:
    doc = load("pilot.yml")
    assert set(doc["on"]) == {"workflow_dispatch"}  # manual only
    inputs = doc["on"]["workflow_dispatch"]["inputs"]
    assert inputs["n"]["default"] == config.PILOT_N == 5
    assert set(inputs) == {"n", "vectors", "calibrate"}
    job = doc["jobs"]["pilot"]
    assert job["environment"] == "modal-gpu"
    assert job["timeout-minutes"] == 350
    runs = " ".join(step.get("run", "") for step in job["steps"])
    assert 'modal_app.py::pilot --n "$N" --yes' in runs
    assert "GITHUB_STEP_SUMMARY" in runs
    assert "uv sync --locked --only-group modal" in runs


def test_deploy_workflow() -> None:
    doc = load("deploy.yml")
    assert doc["on"]["workflow_run"] == {"workflows": ["CI"], "types": ["completed"], "branches": ["main"]}
    assert "workflow_dispatch" in doc["on"]
    job = doc["jobs"]["deploy"]
    assert job["environment"] == "modal"
    assert "conclusion == 'success'" in job["if"]
    assert set(job["env"]) == {"MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"}
    assert "modal deploy modal_app.py" in " ".join(step.get("run", "") for step in job["steps"])


def test_release_workflow() -> None:
    doc = load("release.yml")
    assert doc["on"] == {"push": {"tags": ["v*"]}}
    assert doc["jobs"]["ci"]["uses"] == "./.github/workflows/ci.yml"
    release = doc["jobs"]["release"]
    assert release["needs"] == "ci"
    runs = " ".join(step.get("run", "") for step in release["steps"])
    assert 'test "$TAG" = "v$PYPROJECT"' in runs
    assert 'test "$PYPROJECT" = "$INIT"' in runs
    assert "uv build" in runs
    assert "gh release create" in runs


def test_dependabot_and_pr_template() -> None:
    doc = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
    ecosystems = {u["package-ecosystem"]: u for u in doc["updates"]}
    assert set(ecosystems) == {"github-actions", "uv"}
    ignored = {i["dependency-name"] for i in ecosystems["uv"]["ignore"]}
    assert "agentdojo" in ignored
    template = (ROOT / ".github" / "pull_request_template.md").read_text(encoding="utf-8")
    assert "Does this change the dataset?" in template


def test_ci_workflow_saves_minutes() -> None:
    doc = load("ci.yml")
    assert set(doc["on"]) == {"push", "pull_request", "workflow_dispatch", "workflow_call"}
    assert doc["on"]["push"] is None  # every branch
    assert doc["jobs"]["unit"]["strategy"]["matrix"]["python"] == ["3.11", "3.12"]
    unit_runs = " ".join(step.get("run", "") for step in doc["jobs"]["unit"]["steps"])
    assert '-m "not integration"' in unit_runs
    integration = doc["jobs"]["integration"]
    assert integration["env"]["UV_PYTHON"] == "3.11"
    condition = integration["if"]
    for clause in (
        "github.event_name == 'pull_request'",
        "github.event_name == 'workflow_dispatch'",
        "github.ref == 'refs/heads/main'",
        "startsWith(github.ref, 'refs/tags/v')",
    ):
        assert clause in condition
    runs = " ".join(step.get("run", "") for step in integration["steps"])
    assert "-m integration --cov --cov-append" in runs
    assert "--fail-under=90" in runs
    assert "full 3.11 / 3.12" in (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")


def test_modal_retries() -> None:
    assert config.MODAL_RETRIES_RUN == 1
    assert config.MODAL_RETRIES_GRID == 0
    source = (ROOT / "modal_app.py").read_text(encoding="utf-8")
    assert "@app.function(**GPU_FN, retries=config.MODAL_RETRIES_RUN)\ndef run_shard(" in source
    assert "@app.function(**GPU_FN, retries=config.MODAL_RETRIES_GRID)\ndef grid_shard(" in source
    assert source.count("retries=") == 2
