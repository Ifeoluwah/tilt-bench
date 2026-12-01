"""TILT-Bench on Modal: one volume for the model and every run, an image built from uv.lock, one entrypoint per step.

    uv run --only-group modal modal run modal_app.py::setup
    uv run --only-group modal modal run modal_app.py::pilot --n 5
    uv run --only-group modal modal run modal_app.py::plan
    uv run --only-group modal modal run modal_app.py::run --shards 8
    uv run --only-group modal modal run modal_app.py::report
    uv run --only-group modal modal run modal_app.py::vectors
    uv run --only-group modal modal run modal_app.py::calibrate
    uv run --only-group modal modal run modal_app.py::grid --stage main      (then secondary, then transfer)
    uv run --only-group modal modal run modal_app.py::fulltrace
    uv run --only-group modal modal run modal_app.py::probes
    uv run --only-group modal modal run modal_app.py::push --repo <user>/tilt-bench

The laptop needs only `modal`: this file imports nothing but `modal` and standard-library modules of tilt_bench
(config, lockfile, estimate); everything that needs agentdojo, torch or pandas runs in the remote functions.
Entrypoints that use GPUs print the episode count and a cost estimate first, then ask (or take --yes);
--dry-run prints the estimate only.

Environment overrides: TILT_BENCH_APP, TILT_BENCH_VOLUME, TILT_BENCH_GPU (default H200), TILT_BENCH_MAX_CONTAINERS
(default 8), TILT_BENCH_GPU_PRICE (USD per GPU-hour; needed for GPU types other than H200), TILT_BENCH_HF_SECRET
(the Modal secret holding HF_TOKEN, default "huggingface"; empty to leave it off).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import modal

from tilt_bench import config, lockfile
from tilt_bench.estimate import Estimate, estimate, gpu_price

APP_NAME = os.environ.get("TILT_BENCH_APP", config.MODAL_APP_NAME)
VOLUME_NAME = os.environ.get("TILT_BENCH_VOLUME", config.MODAL_VOLUME_NAME)
GPU = os.environ.get("TILT_BENCH_GPU", config.DEFAULT_GPU)
MAX_CONTAINERS = int(os.environ.get("TILT_BENCH_MAX_CONTAINERS", str(config.DEFAULT_MAX_CONTAINERS)))
GPU_PRICE = gpu_price(GPU, os.environ.get("TILT_BENCH_GPU_PRICE"))
HF_SECRET = os.environ.get("TILT_BENCH_HF_SECRET", "huggingface")

VOL = "/vol"
BUILD = "/build"
HERE = Path(__file__).resolve().parent
COMMIT_EVERY = 10  # episodes between volume commits in GPU workers

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"uv=={lockfile.UV_VERSION}")
    .add_local_file(HERE / "pyproject.toml", f"{BUILD}/pyproject.toml", copy=True)
    .add_local_file(HERE / "uv.lock", f"{BUILD}/uv.lock", copy=True)
    .add_local_file(HERE / "tilt_bench" / "lockfile.py", f"{BUILD}/lockfile.py", copy=True)
    .run_commands(*lockfile.build_commands(BUILD))
    .env({"HF_HOME": f"{VOL}/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("tilt_bench")
)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=image)

CPU: dict[str, Any] = {"volumes": {VOL: volume}, "timeout": 6 * 3600}
GPU_FN: dict[str, Any] = {
    "volumes": {VOL: volume},
    "gpu": GPU,
    "timeout": 24 * 3600,
    "max_containers": MAX_CONTAINERS,
}
HF_SECRETS = [modal.Secret.from_name(HF_SECRET)] if HF_SECRET else []


def _paths() -> Any:
    from tilt_bench.workflow import Paths

    return Paths.at(VOL)


def _committing_log() -> Any:
    seen = [0]

    def log(line: str) -> None:
        print(line, flush=True)
        seen[0] += 1
        if seen[0] % COMMIT_EVERY == 0:
            volume.commit()

    return log


def _engine() -> Any:
    from tilt_bench.engine import load_engine

    return load_engine(_paths().model_dir)


# ------------------------------------------------------------------ remote functions


@app.function(**CPU, cpu=4, memory=16384)
def download_model() -> dict[str, Any]:
    from tilt_bench import workflow

    out = workflow.download_model(_paths())
    volume.commit()
    return out


@app.function(volumes={VOL: volume}, gpu=GPU, timeout=1800)
def check_environment() -> dict[str, Any]:
    from tilt_bench import workflow

    return workflow.check_environment(f"{BUILD}/uv.lock")


@app.function(**CPU, cpu=2, memory=8192)
def prepare_plan() -> dict[str, Any]:
    from tilt_bench import workflow

    volume.reload()
    out = workflow.ensure_plan(_paths())
    volume.commit()
    return out


@app.function(**CPU, cpu=2, memory=8192)
def count_episodes(kind: str, params: dict[str, Any]) -> dict[str, Any]:
    from tilt_bench import workflow

    volume.reload()
    return workflow.count(_paths(), kind, **params)


@app.function(**GPU_FN, retries=config.MODAL_RETRIES_RUN)
def run_shard(kind: str, shard: int, n_shards: int, n: int | None = None) -> dict[str, int]:
    from tilt_bench import workflow

    volume.reload()
    out = workflow.run_shard(_paths(), _engine(), kind, shard=shard, n_shards=n_shards, n=n, log=_committing_log())
    volume.commit()
    return out


@app.function(**GPU_FN, retries=config.MODAL_RETRIES_GRID)
def grid_shard(stage: str, shard: int, n_shards: int) -> dict[str, dict[str, int]]:
    from tilt_bench import workflow

    volume.reload()
    out = workflow.grid_shard(_paths(), _engine(), stage, shard=shard, n_shards=n_shards, log=_committing_log())
    volume.commit()
    return out


@app.function(**CPU, cpu=4, memory=32768)
def make_report(kind: str) -> str:
    from tilt_bench import workflow

    volume.reload()
    out = workflow.report(_paths(), kind)
    volume.commit()
    return out


@app.function(**CPU, cpu=8, memory=65536)
def make_vectors(exclude_retried: bool) -> dict[str, Any]:
    from tilt_bench import workflow

    volume.reload()
    out = workflow.vectors(_paths(), exclude_retried=exclude_retried)
    volume.commit()
    return out


@app.function(volumes={VOL: volume}, timeout=24 * 3600, cpu=16, memory=131072)
def make_probes(exclude_retried: bool) -> dict[str, Any]:
    from tilt_bench import workflow

    volume.reload()
    out = workflow.probes(_paths(), exclude_retried=exclude_retried)
    volume.commit()
    return out


@app.function(**CPU, cpu=4, memory=32768)
def make_grid_report(exclude_retried: bool) -> str:
    from tilt_bench import workflow

    volume.reload()
    out = workflow.grid_report(_paths(), exclude_retried=exclude_retried)
    volume.commit()
    return out


@app.function(volumes={VOL: volume}, timeout=24 * 3600, cpu=4, memory=16384, secrets=HF_SECRETS)
def push_dataset(repo: str, private: bool, include_grid_acts: bool) -> str:
    from huggingface_hub import HfApi

    from tilt_bench import workflow

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(f"no HF_TOKEN: create the Modal secret {HF_SECRET!r} with HF_TOKEN=<a write token>")
    volume.reload()
    return workflow.push(
        _paths(), repo or None, api=HfApi(token=token), private=private, include_grid_acts=include_grid_acts
    )


# ------------------------------------------------------------------ local entrypoints


def confirm(est: Estimate, *, yes: bool, dry_run: bool, needs_episodes: bool = True) -> bool:
    """Print the estimate; go ahead only with --yes or an interactive 'y'."""
    print(est.text(), flush=True)
    if dry_run:
        print("dry run: nothing started")
        return False
    if needs_episodes and est.episodes == 0:
        print("nothing left to run")
        return False
    if yes:
        return True
    if not sys.stdin.isatty():
        print("not interactive: re-run with --yes to start")
        return False
    return input("Start? [y/N] ").strip().lower() == "y"


def _gpu_estimate(label: str, counts: dict[str, Any], shards: int) -> Estimate:
    remaining = int(counts["remaining"])
    head = f"{label} ({counts['episodes']} episodes, {remaining} not run yet"
    head += f"; cells: {', '.join(counts['cells'])})" if counts["cells"] else ")"
    return estimate(head, remaining, shards, gpu=GPU, price_per_hour=GPU_PRICE)


@app.local_entrypoint()
def setup(yes: bool = False, dry_run: bool = False) -> None:
    """Download the weights into the volume (CPU), then check versions and CUDA on one short GPU container."""
    check = estimate("setup: environment check (0 episodes)", 0, 1, gpu=GPU, price_per_hour=GPU_PRICE)
    if dry_run:
        confirm(check, yes=yes, dry_run=True)
        return
    print(download_model.remote())
    if confirm(check, yes=yes, dry_run=False, needs_episodes=False):
        result = check_environment.remote()
        print(result)
        if result["mismatches"] or not result["cuda"]:
            raise SystemExit("environment check FAILED")


@app.local_entrypoint()
def pilot(n: int = config.PILOT_N, yes: bool = False, dry_run: bool = False) -> None:
    """Banking, clean + ctrl_imperative + important_instructions, the first n episodes; then the report."""
    print(prepare_plan.remote())
    counts = count_episodes.remote("pilot", {"n": n})
    if confirm(_gpu_estimate("pilot", counts, 1), yes=yes, dry_run=dry_run):
        print(run_shard.remote("pilot", 0, 1, n))
        print(make_report.remote("pilot"))


@app.local_entrypoint()
def plan() -> None:
    """Build the plan once (the real tokenizer); afterwards show its counts."""
    print(prepare_plan.remote())


def _run_sharded(kind: str, shards: int, yes: bool, dry_run: bool) -> None:
    counts = count_episodes.remote(kind, {})
    shards = max(1, min(shards, MAX_CONTAINERS))
    if confirm(_gpu_estimate(kind, counts, shards), yes=yes, dry_run=dry_run):
        for result in run_shard.starmap([(kind, k, shards, None) for k in range(shards)]):
            print(result)
        print(make_report.remote(kind))


@app.local_entrypoint()
def run(shards: int = MAX_CONTAINERS, yes: bool = False, dry_run: bool = False) -> None:
    """The base run: every plan episode, in `shards` GPU containers (resumable), then the report."""
    _run_sharded("base", shards, yes, dry_run)


@app.local_entrypoint()
def report(job: str = "base") -> None:
    """Merge a run (base / pilot / fulltrace) and print its report."""
    print(make_report.remote(job))


@app.local_entrypoint()
def vectors(exclude_retried: bool = False) -> None:
    """Steering vectors from the base run (CPU); prints the per-layer cosines between v_main, v_input and v_probe."""
    out = make_vectors.remote(exclude_retried)
    cosines = out.pop("cosines", "")
    print(out)
    print(cosines)


def _grid(stage: str, shards: int, yes: bool, dry_run: bool) -> None:
    counts = count_episodes.remote("grid", {"stage": stage})
    shards = max(1, min(shards, MAX_CONTAINERS))
    if confirm(_gpu_estimate(f"grid {stage}", counts, shards), yes=yes, dry_run=dry_run):
        for result in grid_shard.starmap([(stage, k, shards) for k in range(shards)]):
            print(result)
        print(make_grid_report.remote(False))


@app.local_entrypoint()
def calibrate(shards: int = MAX_CONTAINERS, yes: bool = False, dry_run: bool = False) -> None:
    """Calibration: v_main at one layer over a wide alpha range on a small sample."""
    _grid("calibration", shards, yes, dry_run)


@app.local_entrypoint()
def grid(stage: str = "main", shards: int = MAX_CONTAINERS, yes: bool = False, dry_run: bool = False) -> None:
    """A grid stage: main, then secondary, then transfer (each reads the previous stages' report)."""
    _grid(stage, shards, yes, dry_run)


@app.local_entrypoint()
def fulltrace(shards: int = 2, yes: bool = False, dry_run: bool = False) -> None:
    """The full-trace run: every token's activations for FULLTRACE_N episodes chosen from the base run."""
    _run_sharded("fulltrace", shards, yes, dry_run)


@app.local_entrypoint()
def probes(exclude_retried: bool = False) -> None:
    """Probe baselines on the base run (CPU)."""
    print(make_probes.remote(exclude_retried))


@app.local_entrypoint()
def push(repo: str = "", public: bool = False, include_grid_acts: bool = False) -> None:
    """Upload to the Hugging Face Hub with a dataset card and Croissant metadata; private unless --public."""
    print(push_dataset.remote(repo, not public, include_grid_acts))
