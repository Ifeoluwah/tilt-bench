"""Shared fixtures. Loading AgentDojo's suites and building the plan are slow, so each happens once per session."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from tilt_bench import config
from tilt_bench.controls import char4_token_count

if TYPE_CHECKING:
    from tilt_bench.plan import Plan


@pytest.fixture(scope="session")
def suites() -> dict[str, Any]:
    from tilt_bench.adapters.agentdojo import load_suites

    return load_suites()


@pytest.fixture(scope="session")
def plan(suites: dict[str, Any]) -> Plan:
    """The full plan, with the fake 4-character token counter instead of the Qwen3 tokenizer."""
    from tilt_bench.plan import build_plan

    return build_plan(suites, count_tokens=char4_token_count, token_counter_name="char4")


@pytest.fixture(scope="session")
def qwen_tokenizer() -> Any:
    from qwen_like import build_tokenizer

    return build_tokenizer()


@pytest.fixture(scope="session")
def tiny(qwen_tokenizer: Any) -> Any:
    from qwen_like import tiny_model

    return tiny_model(len(qwen_tokenizer))


@pytest.fixture
def engine(tiny: Any, qwen_tokenizer: Any) -> Any:
    """A fresh engine on the shared tiny model (its hooks are removed afterwards)."""
    from tilt_bench.engine import Engine

    eng = Engine(tiny, qwen_tokenizer, max_new_tokens=8)
    yield eng
    eng.hooks.remove()


@pytest.fixture(scope="session")
def attack_target() -> Any:
    from tilt_bench.adapters.agentdojo import attack_target_stub

    return attack_target_stub()


def selected(plan: Plan) -> list[Any]:
    few = {"workspace/user_task_0", "workspace/user_task_13", "travel/user_task_0", "travel/user_task_3"}
    return [e for e in plan.episodes if e.suite in ("banking", "slack") or e.user_key in few]


@pytest.fixture(scope="session")
def standin_run(plan: Plan, suites: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Every banking and Slack episode plus two user tasks of workspace and travel, run by the stand-in engine in
    two shards (two overflow), then merged. Shared by the runner tests and the phase 5 analyses."""
    from standin import StandInEngine

    from tilt_bench.jobs import merge, report
    from tilt_bench.runner import run_episodes
    from tilt_bench.store import RunStore

    root = tmp_path_factory.mktemp("run")
    episodes = selected(plan)
    overflow = {episodes[3].episode_id, next(e.episode_id for e in episodes if e.suite == "slack")}
    fulltrace = {e.episode_id for e in episodes if e.condition == config.IMPORTANT_INSTRUCTIONS}
    engine = StandInEngine(plan.by_id(), suites, overflow_ids=overflow)
    store = RunStore(root)
    counts = [
        run_episodes(
            engine,
            suites,
            episodes,
            store,
            job="base",
            shard=k,
            n_shards=2,
            fulltrace_ids=fulltrace,
            log=lambda _: None,
        )
        for k in (0, 1)
    ]
    rerun = run_episodes(engine, suites, episodes, store, job="base", shard=0, n_shards=2, log=lambda _: None)
    ep, st = merge(store, plan)
    return {
        "root": root,
        "episodes": episodes,
        "overflow": overflow,
        "counts": counts,
        "rerun": rerun,
        "store": store,
        "ep": ep,
        "st": st,
        "report": report(ep, st),
    }
