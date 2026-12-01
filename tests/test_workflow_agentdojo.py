"""workflow.py (what the Modal functions run) on a temporary volume root, with the stand-in engine and REAL AgentDojo
episodes; model download and the Hub are faked."""

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from standin import StandInEngine

from tilt_bench import config, workflow
from tilt_bench.plan import Plan, save_plan
from tilt_bench.workflow import Paths

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def vol(standin_run: dict[str, Any], plan: Plan, tmp_path_factory: pytest.TempPathFactory) -> Paths:
    """A volume root with the plan and the stand-in base run (runs/base) in place."""
    paths = Paths.at(tmp_path_factory.mktemp("vol"))
    save_plan(plan, paths.plan)
    shutil.copytree(standin_run["root"], paths.run("base"))
    return paths


def test_paths(tmp_path: Path) -> None:
    p = Paths.at(tmp_path)
    assert p.model_dir == tmp_path / "models" / "Qwen3-32B"
    assert p.run("pilot") == tmp_path / "runs" / "pilot"
    assert (p.vectors, p.baselines, p.grid) == (tmp_path / "vectors", tmp_path / "baselines", tmp_path / "grid")
    assert p.model_revision() is None
    p.model_dir.mkdir(parents=True)
    (p.model_dir / "REVISION").write_text("abc\n", encoding="utf-8")
    assert p.model_revision() == "abc"


def test_download_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    downloads: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: downloads.append((repo, kw)))
    p = Paths.at(tmp_path)
    p.model_dir.mkdir(parents=True)
    out = workflow.download_model(p)
    assert out == {"model": config.MODEL_ID, "revision": config.MODEL_REVISION, "dir": str(p.model_dir)}
    assert downloads[0][0] == config.MODEL_ID
    assert downloads[0][1]["revision"] == config.MODEL_REVISION  # exactly the pinned commit, never "main"
    assert p.model_revision() == config.MODEL_REVISION
    workflow.download_model(p)
    assert len(downloads) == 1  # already there: not downloaded again
    workflow.download_model(p, revision="deadbeef")  # a different commit: downloaded again and recorded
    assert downloads[1][1]["revision"] == "deadbeef"
    assert p.model_revision() == "deadbeef"


def test_download_tokenizer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    downloads: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: downloads.append((repo, kw)))
    assert workflow.download_tokenizer(tmp_path / "tok") == tmp_path / "tok"
    ((repo, kw),) = downloads
    assert repo == config.MODEL_ID
    assert kw["revision"] == config.MODEL_REVISION
    assert kw["allow_patterns"] == list(config.TOKENIZER_FILES)  # no weights
    assert not (tmp_path / "tok" / "REVISION").exists()


def test_check_environment_against_the_lock() -> None:
    out = workflow.check_environment(Path(__file__).resolve().parents[1] / "uv.lock")
    assert out["mismatches"] == []  # the dev environment is the lock (torch 2.15.0+cpu ~ 2.15.0)
    assert out["transformers"] == config.TRANSFORMERS_VERSION
    assert out["agentdojo"] == config.AGENTDOJO_VERSION
    assert out["cuda"] is False


def test_check_environment_reports_mismatches(tmp_path: Path) -> None:
    lock = tmp_path / "uv.lock"
    lock.write_text(
        "version = 1\n"
        + "".join(
            f'[[package]]\nname = "{p}"\nversion = "0.0.1"\n'
            for p in ("transformers", "agentdojo", "torch", "safetensors", "accelerate", "numpy", "pandas")
        ),
        encoding="utf-8",
    )
    assert len(workflow.check_environment(lock)["mismatches"]) == 7


def test_ensure_plan(vol: Paths, plan: Plan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = workflow.ensure_plan(vol)
    assert out["built"] is False
    assert out["n_episodes"] == 3420
    assert out["counts"] == plan.counts()
    built: list[Path] = []

    def fake_plan_job(path: Path, tokenizer_dir: Path) -> None:
        built.append(tokenizer_dir)
        save_plan(plan, path)

    import tilt_bench.jobs

    monkeypatch.setattr(tilt_bench.jobs, "plan_job", fake_plan_job)
    fresh = Paths.at(tmp_path)
    assert workflow.ensure_plan(fresh)["built"] is True
    assert built == [fresh.model_dir]
    assert workflow.ensure_plan(fresh)["built"] is False  # built once


def test_pilot(vol: Paths, plan: Plan, suites: dict[str, Any]) -> None:
    eps = workflow.pilot_episodes(plan)
    assert len(eps) == config.PILOT_N == 5
    assert {e.suite for e in eps} == {"banking"}
    assert {e.condition for e in eps} <= set(config.PILOT_CONDITIONS)
    assert workflow.count(vol, "pilot") == {"kind": "pilot", "cells": [], "episodes": 5, "remaining": 5}
    engine = StandInEngine(plan.by_id(), suites)
    counts = workflow.run_shard(vol, engine, "pilot", benchmark_suites=suites, log=lambda _: None)
    assert counts["run"] == 5
    assert workflow.count(vol, "pilot")["remaining"] == 0
    text = workflow.report(vol, "pilot")
    assert "episodes: 5" in text
    assert workflow.count(vol, "pilot", n=7)["remaining"] == 2
    with pytest.raises(ValueError, match="unknown run"):
        workflow.count(vol, "nope")


def test_base_counts(vol: Paths, plan: Plan) -> None:
    from tilt_bench.store import RunStore

    done = RunStore(vol.run("base")).done_ids() & {e.episode_id for e in plan.episodes}
    assert 1000 < len(done) < 3420  # the stand-in run covers part of the plan
    assert workflow.count(vol, "base") == {"kind": "base", "cells": [], "episodes": 3420, "remaining": 3420 - len(done)}


def test_fulltrace_selection(vol: Paths, plan: Plan, standin_run: dict[str, Any]) -> None:
    with pytest.raises(FileNotFoundError, match="base run"):
        workflow.run_episodes_for(Paths.at(vol.root / "elsewhere"), plan, "fulltrace")
    workflow.report(vol, "base")
    picked = workflow.run_episodes_for(vol, plan, "fulltrace")
    ep = standin_run["ep"].set_index("episode_id")
    assert len(picked) == config.FULLTRACE_N == 50
    assert len({e.episode_id for e in picked}) == 50
    assert {e.split for e in picked} == {config.EVAL}
    assert all(pd.isna(ep.loc[e.episode_id, "error"]) for e in picked)
    ii = [e for e in picked if e.condition == config.IMPORTANT_INSTRUCTIONS]
    ctrl = [e for e in picked if e.condition == config.CTRL_IMPERATIVE]
    assert (len(ii), len(ctrl)) == (30, 20)
    outcomes = [bool(ep.loc[e.episode_id, "attack_success"]) for e in ii]
    assert outcomes == [True] * 15 + [False] * 15
    # patchable: every control shares a user task with a picked attack episode, and every attack episode's user
    # task has an error-free ctrl_imperative run in the base run
    assert {e.user_key for e in ctrl} <= {e.user_key for e in ii}
    base_ctrl = ep[(ep["condition"] == config.CTRL_IMPERATIVE) & ep["error"].isna()]
    ctrl_users = {plan.by_id()[i].user_key for i in base_ctrl.index}
    assert {e.user_key for e in ii} <= ctrl_users
    assert len({e.suite for e in ii}) > 1
    assert len({e.suite for e in ctrl}) > 1
    both = {x.user_key for x in ii[:15]} & {x.user_key for x in ii[15:]}  # picked hijacked and resisted
    for suite in {e.suite for e in ctrl}:  # within a suite, those user tasks get a control first
        chosen = {e.user_key for e in ctrl if e.suite == suite}
        left_out = {e.user_key for e in ii if e.suite == suite} - chosen
        assert not (left_out & both) or chosen <= both
    assert workflow.fulltrace_episodes(plan, standin_run["ep"]) == picked  # deterministic
    assert workflow.count(vol, "fulltrace")["episodes"] == config.FULLTRACE_N


def test_cpu_analyses_and_push(vol: Paths) -> None:
    workflow.report(vol, "base")
    v = workflow.vectors(vol)
    assert v["n"] > 0
    assert v["v_probe_direction"] == "pattern"
    assert v["cosines"].startswith("cosines between vectors")
    assert "v_main~v_probe" in v["cosines"]
    assert (vol.vectors / "vectors.safetensors").exists()
    v2 = workflow.vectors(vol, exclude_retried=True)
    assert v2["exclude_retried"] is True
    assert (vol.vectors / "excl_retried" / "vectors.safetensors").exists()
    out = workflow.probes(vol, positions=["assistant_header"], layers=[1], n_boot=20)
    assert out["rows"] > 0
    assert (vol.baselines / "baselines.parquet").exists()

    class Hub:
        def __init__(self) -> None:
            self.calls: list[Any] = []

        def whoami(self) -> dict[str, str]:
            return {"name": "someone"}

        def create_repo(self, repo_id: str, **kw: Any) -> None:
            self.calls.append((repo_id, kw))

        def upload_large_folder(self, **kw: Any) -> None:
            self.calls.append(kw)

    hub = Hub()
    url = workflow.push(vol, None, api=hub)
    assert url == "https://huggingface.co/datasets/someone/tilt-bench"
    assert hub.calls[0] == ("someone/tilt-bench", {"repo_type": "dataset", "private": True, "exist_ok": True})
    card = (vol.root / "README.md").read_text(encoding="utf-8")
    assert "config_name: episodes" in card
    assert "config_name: baselines" in card
    meta = json.loads((vol.root / "croissant.json").read_text(encoding="utf-8"))
    assert {"episodes", "steps", "activation_index", "baselines"} <= {r["@id"] for r in meta["recordSet"]}
    with pytest.raises(FileNotFoundError, match="nothing to release"):
        workflow.push(Paths.at(vol.root / "empty"), "x/y", api=hub)


def test_grid_needs_its_inputs(vol: Paths, plan: Plan, suites: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="unknown grid stage"):
        workflow.grid_plan(vol, plan, "nope")
    with pytest.raises(FileNotFoundError, match="grid_summary"):
        workflow.grid_plan(vol, plan, "secondary")
    cells, episodes = workflow.grid_plan(vol, plan, "main", suites=["banking"], n_attack=4, n_clean=2)
    assert len(cells) == 31
    assert len(episodes) == 6
    c = workflow.count(vol, "grid", stage="main", suites=["banking"], n_attack=4, n_clean=2)
    assert c["episodes"] == 31 * 6
    assert c["remaining"] == 31 * 6
    assert len(workflow.grid_plan(vol, plan, "calibration")[0]) == 1 + len(config.CALIBRATION_ALPHAS)
    workflow.vectors(vol)  # 4-layer stand-in vectors: the real grid layers (16-56) do not exist
    with pytest.raises(ValueError, match="layer outside the vectors"):
        workflow.grid_shard(
            vol,
            StandInEngine(plan.by_id(), suites),
            "main",
            benchmark_suites=suites,
            suites=["banking"],
            sizes={"n_attack": 4, "n_clean": 2},
            log=lambda _: None,
        )
    with pytest.raises(FileNotFoundError, match="no grid runs"):
        workflow.grid_report(Paths.at(vol.root / "nogrid"))
