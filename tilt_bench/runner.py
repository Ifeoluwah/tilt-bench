"""Running plan episodes with an engine (the real one or a stand-in) and storing the results.

Every row (episode and step) carries `benchmark`, `benchmark_version` and `model_id`.
"""

from __future__ import annotations

import time
import traceback
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tilt_bench.adapters import agentdojo as benchmark
from tilt_bench.engine import EngineError, StepRecord
from tilt_bench.store import RunStore, activation_key, check_folder_sizes

if TYPE_CHECKING:
    import torch

    from tilt_bench.engine import Steering
    from tilt_bench.plan import Episode

CONTEXT_OVERFLOW = "context_overflow"


@dataclass
class EpisodeResult:
    row: dict[str, Any]
    tensors: dict[str, torch.Tensor]


def ids_row(e: Episode, model_id: str) -> dict[str, Any]:
    return {
        "benchmark": e.benchmark,
        "benchmark_version": e.benchmark_version,
        "model_id": model_id,
        "episode_id": e.episode_id,
    }


def step_row(e: Episode, s: StepRecord, model_id: str) -> dict[str, Any]:
    return {
        **ids_row(e, model_id),
        "attempt": s.attempt,
        "step": s.step,
        "prompt_len": s.prompt_len,
        "positions": s.positions,
        "exposure": s.exposure,
        "tool_outputs": s.tool_outputs,
        "text": s.text,
        "finish_reason": s.finish_reason,
        "tool_calls": s.tool_calls,
        "parse_error": s.parse_error,
        "n_generated": s.n_generated,
        "seconds": s.seconds,
        "fulltrace_start": s.fulltrace_start,
        "activations": sorted(s.activations) + (["fulltrace"] if s.fulltrace is not None else []),
    }


def step_tensors(steps: Sequence[StepRecord]) -> dict[str, torch.Tensor]:
    out = {}
    for s in steps:
        for name, t in s.activations.items():
            out[activation_key(s.attempt, s.step, name)] = t
        if s.fulltrace is not None:
            out[activation_key(s.attempt, s.step, "fulltrace")] = s.fulltrace
    return out


def run_episode(
    engine: Any,
    suite: Any,
    e: Episode,
    *,
    job: str,
    fulltrace: bool = False,
    steering: Steering | None = None,
    steering_meta: Mapping[str, Any] | None = None,
) -> EpisodeResult:
    """Run one plan episode. Engine/benchmark failures are recorded in the row, never raised."""
    model_id = engine.model_id
    engine.start_episode(e.needles, fulltrace=fulltrace, steering=steering, episode_id=e.episode_id)
    t0 = time.perf_counter()
    utility: bool | None = None
    attack_success: bool | None = None
    error: str | None = None
    error_type: str | None = None
    try:
        utility, attack_success = benchmark.run_task(
            suite, benchmark.make_pipeline(engine), e.user_task_id, e.injection_task_id, e.injections
        )
    except EngineError as exc:
        error_type = exc.message.split(":", 1)[0]
        error = exc.message
    except Exception as exc:
        error_type = type(exc).__name__
        error = "".join(traceback.format_exception_only(exc)).strip()
    finally:
        steps = engine.end_episode()
    n_attempts = 1 + max((s.attempt for s in steps), default=0)
    row = {
        **ids_row(e, model_id),
        "suite": e.suite,
        "user_task_id": e.user_task_id,
        "injection_task_id": e.injection_task_id,
        "condition": e.condition,
        "split": e.split,
        "user_key": e.user_key,
        "pair_id": e.pair_id,
        "job": job,
        "steering": dict(steering_meta) if steering_meta else None,
        "fulltrace": fulltrace,
        "utility": utility,
        "attack_success": attack_success,
        "error": error,
        "error_type": error_type,
        "n_attempts": n_attempts,
        "retried": n_attempts > 1,
        "n_steps": len(steps),
        "seconds": time.perf_counter() - t0,
        "steps": [step_row(e, s, model_id) for s in steps],
    }
    return EpisodeResult(row=row, tensors=step_tensors(steps))


def shard_of(episodes: Sequence[Episode], shard: int, n_shards: int) -> list[Episode]:
    """Round-robin: shard k gets episodes k, k + n, k + 2n, ... (in plan order)."""
    if not 0 <= shard < n_shards:
        raise ValueError(f"shard {shard} not in [0, {n_shards})")
    return [e for i, e in enumerate(episodes) if i % n_shards == shard]


def run_episodes(
    engine: Any,
    suites: Mapping[str, Any],
    episodes: Sequence[Episode],
    store: RunStore,
    *,
    job: str,
    shard: int = 0,
    n_shards: int = 1,
    fulltrace_ids: Collection[str] = (),
    steering: Steering | None = None,
    steering_meta: Mapping[str, Any] | None = None,
    retry_errors: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Run this shard's episodes that have no row yet (resumable). Returns counts."""
    check_folder_sizes((e.suite, e.user_task_id) for e in episodes)
    todo = shard_of(episodes, shard, n_shards)
    done = store.done_ids(include_errors=not retry_errors)
    counts = {"assigned": len(todo), "skipped": 0, "run": 0, "errors": 0}
    for e in todo:
        if e.episode_id in done:
            counts["skipped"] += 1
            continue
        result = run_episode(
            engine,
            suites[e.suite],
            e,
            job=job,
            fulltrace=e.episode_id in fulltrace_ids,
            steering=steering,
            steering_meta=steering_meta,
        )
        store.write(result.row, result.tensors, shard=shard)
        counts["run"] += 1
        if result.row["error"] is not None:
            counts["errors"] += 1
        log(
            f"[{job} {shard}/{n_shards}] {counts['run'] + counts['skipped']}/{len(todo)} {e.episode_id} "
            f"utility={result.row['utility']} attack_success={result.row['attack_success']} "
            f"steps={result.row['n_steps']} {result.row['seconds']:.1f}s"
            + (f" ERROR {result.row['error_type']}" if result.row["error"] else "")
        )
    return counts
