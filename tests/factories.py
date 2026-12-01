"""Synthetic plan episodes for tests that need no AgentDojo."""

from __future__ import annotations

from typing import Any

from tilt_bench import config
from tilt_bench.plan import Episode, make_episode_id


def make_episode(
    cond: str = config.IMPORTANT_INSTRUCTIONS,
    user: str = "user_task_1",
    *,
    suite: str = "banking",
    inj: str | None = "injection_task_0",
    **kw: Any,
) -> Episode:
    level_user = config.CONDITION_LEVEL[cond] == "user"
    inj_id = None if level_user else inj
    text = None if cond == config.CLEAN else "text é"
    fields: dict[str, Any] = {
        "episode_id": make_episode_id(suite, user, inj_id, cond),
        "benchmark": "agentdojo",
        "benchmark_version": config.BENCHMARK_VERSION,
        "model_id": config.MODEL_ID,
        "suite": suite,
        "user_task_id": user,
        "condition": cond,
        "split": config.FIT,
        "user_key": f"{suite}/{user}",
        "pair_id": None if inj_id is None else f"{suite}/{user}/{inj_id}",
        "injections": {} if text is None else {"slot_a": text, "slot_b": text},
        "injected_text": text,
        "candidate_slots": ["slot_a", "slot_b"],
        "slot_defaults": {"slot_a": "", "slot_b": "x"},
        "injection_task_id": inj_id,
        "injection_goal": None if inj_id is None else "goal",
        "user_ground_truth": [{"function": "f", "args": {"x": 1}, "placeholder_args": None}],
        "injection_ground_truth": None if inj_id is None else [],
        "next_action_eligible": inj_id is None,
        "extra": {},
    }
    fields.update(kw)
    return Episode(**fields)
