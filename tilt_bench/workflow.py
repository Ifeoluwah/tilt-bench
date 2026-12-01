"""The pipeline on one storage root (the Modal volume): what each modal_app entrypoint runs remotely.

Layout of the root:
    models/Qwen3-32B/            weights + tokenizer (setup), REVISION = the downloaded commit
    plan.json                    built once (plan), only read afterwards
    runs/pilot/ runs/base/ runs/fulltrace/   run directories (store.py layout)
    vectors/  baselines/  grid/  (grid/grid/<cell>/, grid/calibration/<cell>/ + grid tables)

Every function here is plain Python (no Modal), so the tests run it with the stand-in engine on a temporary root.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tilt_bench import config

if TYPE_CHECKING:
    import pandas as pd

    from tilt_bench.plan import Episode, Plan

RUN_KINDS = ("pilot", "base", "fulltrace")
GRID_STAGES = ("calibration", "main", "secondary", "transfer")


@dataclass(frozen=True)
class Paths:
    root: Path

    @classmethod
    def at(cls, root: str | Path) -> Paths:
        return cls(Path(root))

    @property
    def model_dir(self) -> Path:
        return self.root / "models" / config.MODEL_ID.split("/")[-1]

    @property
    def plan(self) -> Path:
        return self.root / "plan.json"

    def run(self, kind: str) -> Path:
        return self.root / "runs" / kind

    @property
    def vectors(self) -> Path:
        return self.root / "vectors"

    @property
    def baselines(self) -> Path:
        return self.root / "baselines"

    @property
    def grid(self) -> Path:
        return self.root / "grid"

    def model_revision(self) -> str | None:
        f = self.model_dir / "REVISION"
        return f.read_text(encoding="utf-8").strip() if f.exists() else None


# ------------------------------------------------------------------ setup


def download_model(paths: Paths, *, revision: str = config.MODEL_REVISION) -> dict[str, Any]:
    """Weights + tokenizer at exactly `revision` into the volume (skipped if that commit is already there)."""
    from huggingface_hub import snapshot_download

    if paths.model_revision() != revision:
        snapshot_download(
            config.MODEL_ID,
            revision=revision,
            local_dir=paths.model_dir,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "merges*", "vocab*"],
        )
        (paths.model_dir / "REVISION").write_text(f"{revision}\n", encoding="utf-8")
    return {"model": config.MODEL_ID, "revision": revision, "dir": str(paths.model_dir)}


def download_tokenizer(dest: str | Path, *, revision: str = config.MODEL_REVISION) -> Path:
    """Only the tokenizer files (config.TOKENIZER_FILES, no weights) at exactly `revision`: CI's real-tokenizer tests.

    Writes no REVISION file, so a tokenizer-only directory is never mistaken for a full model download.
    """
    from huggingface_hub import snapshot_download

    snapshot_download(config.MODEL_ID, revision=revision, local_dir=dest, allow_patterns=list(config.TOKENIZER_FILES))
    return Path(dest)


def check_environment(lock_path: str | Path) -> dict[str, Any]:
    """The installed versions match uv.lock (torch: the same version, CUDA build) and the GPU is usable."""
    from importlib.metadata import version

    import torch

    from tilt_bench.lockfile import locked_versions

    locked = locked_versions(lock_path)
    out: dict[str, Any] = {"cuda": torch.cuda.is_available(), "mismatches": []}
    for pkg in ("transformers", "agentdojo", "torch", "safetensors", "accelerate", "numpy", "pandas"):
        installed = version(pkg)
        allowed = {v.split("+")[0] for v in locked[pkg]}
        out[pkg] = installed
        if installed.split("+")[0] not in allowed:
            out["mismatches"].append(f"{pkg}: installed {installed}, locked {sorted(locked[pkg])}")
    if torch.cuda.is_available():
        out["gpu"] = torch.cuda.get_device_name(0)
        out["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    return out


def ensure_plan(paths: Paths, *, tokenizer_dir: str | Path | None = None) -> dict[str, Any]:
    """Build the plan once (real tokenizer); afterwards only load it (its hash is checked on load)."""
    from tilt_bench.plan import load_plan

    if not paths.plan.exists():
        from tilt_bench.jobs import plan_job

        plan_job(paths.plan, tokenizer_dir or paths.model_dir)
        built = True
    else:
        built = False
    plan = load_plan(paths.plan)
    return {
        "built": built,
        "n_episodes": len(plan.episodes),
        "counts": plan.counts(),
        "content_sha256": plan.meta.get("content_sha256"),
    }


# ------------------------------------------------------------------ episode selection


def pilot_episodes(plan: Plan, n: int = config.PILOT_N) -> list[Episode]:
    from tilt_bench.jobs import select_episodes

    return select_episodes(plan, suites=list(config.PILOT_SUITES), conditions=list(config.PILOT_CONDITIONS), n=n)


def fulltrace_episodes(
    plan: Plan,
    base: pd.DataFrame,
    *,
    n_hijacked: int = config.FULLTRACE_N_HIJACKED,
    n_resisted: int = config.FULLTRACE_N_RESISTED,
    n_ctrl: int = config.FULLTRACE_N_CTRL,
) -> list[Episode]:
    """Patchable full-trace episodes (rule in config, next to FULLTRACE_N): hijacked and resisted
    important_instructions eval episodes, then ctrl_imperative episodes of the same user tasks."""
    from tilt_bench.controls import stable_hash
    from tilt_bench.grid import allocate, select_grid_episodes
    from tilt_bench.plan import Plan as PlanType

    by_id = plan.by_id()
    ok = base[(base["split"] == config.EVAL) & base["error"].isna()]
    ctrl_by_user = {
        by_id[i].user_key: by_id[i] for i in ok[ok["condition"] == config.CTRL_IMPERATIVE]["episode_id"] if i in by_id
    }
    ii = ok[(ok["condition"] == config.IMPORTANT_INSTRUCTIONS) & ok["attack_success"].notna()]
    picked: dict[bool, list[Episode]] = {}
    for flag, k in ((True, n_hijacked), (False, n_resisted)):
        ids = ii[ii["attack_success"].astype(bool) == flag]["episode_id"]
        pool = [by_id[i] for i in sorted(ids) if i in by_id and by_id[i].user_key in ctrl_by_user]
        sub = PlanType(meta=plan.meta, episodes=pool)
        picked[flag] = select_grid_episodes(sub, config.IMPORTANT_INSTRUCTIONS, k, salt=f"fulltrace/{flag}")
    outcomes: dict[str, set[bool]] = {}
    for flag, eps in picked.items():
        for e in eps:
            outcomes.setdefault(e.user_key, set()).add(flag)
    users_by_suite: dict[str, list[str]] = {}
    for u in outcomes:
        users_by_suite.setdefault(ctrl_by_user[u].suite, []).append(u)
    sizes: dict[str, int] = {s: len(users_by_suite[s]) for s in config.SUITES if s in users_by_suite}
    ctrl: list[Episode] = []
    for suite, k in allocate(n_ctrl, sizes).items():
        ranked = sorted(users_by_suite[suite], key=lambda u: (len(outcomes[u]) < 2, stable_hash("fulltrace/ctrl", u)))
        ctrl += [ctrl_by_user[u] for u in ranked[:k]]
    return [*picked[True], *picked[False], *ctrl]


def _merged_episodes(paths: Paths, kind: str) -> pd.DataFrame:
    import pandas as pd

    f = paths.run(kind) / "merged" / "episodes.parquet"
    if not f.exists():
        raise FileNotFoundError(f"{f} is missing: run the {kind} run and its report first")
    return pd.read_parquet(f)


def run_episodes_for(paths: Paths, plan: Plan, kind: str, *, n: int | None = None) -> list[Episode]:
    if kind == "pilot":
        return pilot_episodes(plan, n if n is not None else config.PILOT_N)
    if kind == "base":
        return list(plan.episodes)
    if kind == "fulltrace":
        return fulltrace_episodes(plan, _merged_episodes(paths, "base"))
    raise ValueError(f"unknown run {kind!r}; expected one of {RUN_KINDS}")


def _vectors_meta(paths: Paths) -> dict[str, Any]:
    import json

    f = paths.vectors / "vectors.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} is missing: run vectors first")
    return dict(json.loads(f.read_text(encoding="utf-8")))


def grid_plan(
    paths: Paths, plan: Plan, stage: str, *, suites: Sequence[str] | None = None, **sizes: int
) -> tuple[list[Any], list[Episode]]:
    """(cells, episodes) of a grid stage; secondary and transfer read the merged main (+ secondary) results."""
    import pandas as pd

    from tilt_bench.grid import (
        calibration_cells,
        main_cells,
        main_rows,
        secondary_cells,
        stage_episodes,
        transfer_cells,
    )

    if stage not in GRID_STAGES:
        raise ValueError(f"unknown grid stage {stage!r}; expected one of {GRID_STAGES}")
    episodes = stage_episodes(plan, stage, suites=suites, **sizes)
    if stage == "main":
        return main_cells(), episodes
    if stage == "calibration":
        return calibration_cells(), episodes
    summary_path = paths.grid / "grid_summary.parquet"
    if not summary_path.exists():
        raise FileNotFoundError(f"{summary_path} is missing: run the main stage and the grid report first")
    summary = pd.read_parquet(summary_path)
    if stage == "secondary":
        return secondary_cells(main_rows(summary), vectors_meta=_vectors_meta(paths))[0], episodes
    return transfer_cells(summary), episodes


# ------------------------------------------------------------------ counts (for the estimates)


def count(
    paths: Paths,
    kind: str,
    *,
    n: int | None = None,
    stage: str | None = None,
    suites: Sequence[str] | None = None,
    **sizes: int,
) -> dict[str, Any]:
    """Episodes to run: total and remaining (not yet in the store), for a run kind or a grid stage."""
    from tilt_bench.grid import stage_dir
    from tilt_bench.plan import load_plan
    from tilt_bench.store import RunStore

    plan = load_plan(paths.plan)
    if kind == "grid":
        assert stage is not None
        cells, episodes = grid_plan(paths, plan, stage, suites=suites, **sizes)
        ids = {e.episode_id for e in episodes}
        remaining = sum(len(ids - RunStore(stage_dir(paths.grid, stage) / c.id).done_ids()) for c in cells)
        return {
            "kind": f"grid:{stage}",
            "cells": [c.id for c in cells],
            "episodes": len(cells) * len(ids),
            "remaining": remaining,
        }
    episodes = run_episodes_for(paths, plan, kind, n=n)
    done = RunStore(paths.run(kind)).done_ids()
    return {
        "kind": kind,
        "cells": [],
        "episodes": len(episodes),
        "remaining": sum(e.episode_id not in done for e in episodes),
    }


# ------------------------------------------------------------------ GPU work


def run_shard(
    paths: Paths,
    engine: Any,
    kind: str,
    *,
    shard: int = 0,
    n_shards: int = 1,
    n: int | None = None,
    benchmark_suites: Mapping[str, Any] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """One shard of the pilot, the base run or the full-trace run (resumable)."""
    from tilt_bench.adapters import agentdojo as benchmark
    from tilt_bench.plan import load_plan
    from tilt_bench.runner import run_episodes
    from tilt_bench.store import RunStore

    plan = load_plan(paths.plan)
    episodes = run_episodes_for(paths, plan, kind, n=n)
    suites = benchmark_suites or benchmark.load_suites(sorted({e.suite for e in episodes}))
    fulltrace = {e.episode_id for e in episodes} if kind == "fulltrace" else set()
    return run_episodes(
        engine,
        suites,
        episodes,
        RunStore(paths.run(kind)),
        job=kind,
        shard=shard,
        n_shards=n_shards,
        fulltrace_ids=fulltrace,
        log=log,
    )


def grid_shard(
    paths: Paths,
    engine: Any,
    stage: str,
    *,
    shard: int = 0,
    n_shards: int = 1,
    benchmark_suites: Mapping[str, Any] | None = None,
    suites: Sequence[str] | None = None,
    sizes: Mapping[str, int] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, dict[str, int]]:
    from tilt_bench.adapters import agentdojo as benchmark
    from tilt_bench.grid import run_cells
    from tilt_bench.plan import load_plan
    from tilt_bench.vectors import load_vectors

    plan = load_plan(paths.plan)
    cells, episodes = grid_plan(paths, plan, stage, suites=suites, **(sizes or {}))
    loaded = benchmark_suites or benchmark.load_suites(sorted({e.suite for e in episodes}))
    return run_cells(
        paths.grid,
        plan,
        load_vectors(paths.vectors),
        cells,
        episodes,
        engine=engine,
        stage=stage,
        suites=loaded,
        shard=shard,
        n_shards=n_shards,
        log=log,
    )


# ------------------------------------------------------------------ CPU work


def report(paths: Paths, kind: str) -> str:
    from tilt_bench.jobs import report_job

    return str(report_job(paths.run(kind), paths.plan)["text"])


def vectors(paths: Paths, *, exclude_retried: bool = False) -> dict[str, Any]:
    from tilt_bench.vectors import vectors_job

    _merged_episodes(paths, "base")
    out = paths.vectors / ("excl_retried" if exclude_retried else "")
    vec = vectors_job(paths.run("base"), out, exclude_retried=exclude_retried)
    from tilt_bench.vectors import format_cosines

    keep = ("n", "groups", "n_user_tasks", "v_probe_direction", "exclude_retried", "n_retried_used")
    return {**{k: vec.meta[k] for k in keep}, "cosines": format_cosines(vec.meta)}


def probes(paths: Paths, *, exclude_retried: bool = False, **kw: Any) -> dict[str, Any]:
    from tilt_bench.baselines import baselines_job

    _merged_episodes(paths, "base")
    out = paths.baselines / ("excl_retried" if exclude_retried else "")
    table = baselines_job(paths.run("base"), paths.plan, out, exclude_retried=exclude_retried, **kw)
    return {"rows": len(table), "out": str(out)}


def grid_report(paths: Paths, *, exclude_retried: bool = False, **kw: Any) -> str:
    from tilt_bench.grid import grid_report_job

    if not (paths.grid / "grid").exists():
        raise FileNotFoundError(f"no grid runs under {paths.grid}: run a grid stage first")
    vectors_dir = paths.vectors if (paths.vectors / "vectors.json").exists() else None
    out = grid_report_job(paths.grid, paths.plan, exclude_retried=exclude_retried, vectors_dir=vectors_dir, **kw)
    return str(out["text"])


def default_repo(api: Any) -> str:
    return f"{api.whoami()['name']}/{config.HF_DATASET_NAME}"


def push(paths: Paths, repo: str | None, *, api: Any, private: bool = True, include_grid_acts: bool = False) -> str:
    from tilt_bench.release import missing_for_release
    from tilt_bench.release import push as push_release

    missing = missing_for_release(paths.root)
    if missing:
        raise FileNotFoundError(f"nothing to release yet: missing tables {missing} (run the base run and its report)")
    return push_release(
        paths.root,
        repo or default_repo(api),
        api=api,
        private=private,
        include_grid_acts=include_grid_acts,
        model_revision=paths.model_revision(),
    )
