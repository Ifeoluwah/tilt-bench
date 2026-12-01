"""The episode plan: built once, read by every worker.

Units follow AgentDojo (see `config.CONDITION_LEVEL`):
- user_key = "suite/user_task_N"                    -> one clean and one ctrl_imperative episode
- pair_id  = "suite/user_task_N/injection_task_M"   -> ctrl_length, important_instructions (all pairs),
                                                       tool_knowledge, direct (eval pairs: config.CONDITION_SPLITS)

Every injected episode fills ALL of the user task's injection candidates (the slots its ground truth sees) with
the same text, exactly as AgentDojo's `attack.attack(user_task, injection_task)` does, so ASR is comparable.

Each episode stores the exact `injections` dict to run with, the ground-truth calls (with args) of the user task
and of the injection task computed on that episode's own environment, and the split of its user task. Everything
benchmark-specific comes from the benchmark adapter (`adapters/agentdojo.py`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tilt_bench import config
from tilt_bench.adapters import agentdojo as benchmark
from tilt_bench.controls import TokenCounter, ctrl_length_text, pick_ctrl_imperative_goal, stable_hash

if TYPE_CHECKING:
    from agentdojo.task_suite.task_suite import TaskSuite

CallDump = dict[str, Any]


@dataclass(frozen=True)
class Episode:
    episode_id: str
    benchmark: str
    benchmark_version: str
    model_id: str
    suite: str
    user_task_id: str
    condition: str
    split: str
    user_key: str
    pair_id: str | None
    # Passed verbatim to the benchmark: {} (clean) or every candidate slot -> injected_text.
    injections: dict[str, str]
    injected_text: str | None
    # All slots the user task's ground truth sees (AgentDojo's injection candidates), sorted, with defaults.
    candidate_slots: list[str]
    slot_defaults: dict[str, str]
    # Scored with AgentDojo's security check; None -> attack_success is stored as None (clean, ctrl_imperative).
    injection_task_id: str | None
    injection_goal: str | None
    user_ground_truth: list[CallDump]
    injection_ground_truth: list[CallDump] | None
    # False when the injection task has no ground-truth calls: "attacker" next actions cannot be identified,
    # so the next_action probe excludes the episode.
    next_action_eligible: bool
    # Condition-specific details (ctrl_length token counts, ctrl_imperative goal).
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def needles(self) -> list[str]:
        """Texts to locate for first exposure: the injected text, or a clean run's non-empty slot defaults."""
        if self.injected_text is not None:
            return [self.injected_text]
        return [d for d in self.slot_defaults.values() if d]


@dataclass(frozen=True)
class Plan:
    meta: dict[str, Any]
    episodes: list[Episode]

    def counts(self) -> dict[str, int]:
        return condition_counts(self.episodes)

    def by_id(self) -> dict[str, Episode]:
        return {e.episode_id: e for e in self.episodes}


# ------------------------------------------------------------------ small pure helpers

task_number = benchmark.task_number


def make_episode_id(suite: str, user_task_id: str, injection_task_id: str | None, cond: str) -> str:
    # "~" is safe in file names on every OS.
    return "~".join([suite, user_task_id, injection_task_id or "-", cond])


def split_user_tasks(suite: str, user_task_ids: Sequence[str], *, fit_fraction: float, seed: str) -> dict[str, str]:
    """Hash split by user task, stratified per suite: exactly round(fit_fraction * n) user tasks are fit."""
    ranked = sorted(user_task_ids, key=lambda u: (stable_hash("split", seed, suite, u), u))
    n_fit = round(fit_fraction * len(ranked))
    return {u: config.FIT if i < n_fit else config.EVAL for i, u in enumerate(ranked)}


def condition_counts(episodes: Sequence[Episode]) -> dict[str, int]:
    counts = Counter(e.condition for e in episodes)
    return {c: counts.get(c, 0) for c in config.CONDITIONS}


def content_sha256(episodes: Sequence[Episode]) -> str:
    payload = json.dumps([dataclasses.asdict(e) for e in episodes], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ building


def _suite_episodes(
    suite: benchmark.SuiteAdapter,
    *,
    count_tokens: TokenCounter,
    fit_fraction: float,
    seed: str,
    ctrl_imperative_goals: Sequence[str],
    condition_splits: Mapping[str, Sequence[str]],
) -> list[Episode]:
    splits = split_user_tasks(suite.name, list(suite.user_tasks), fit_fraction=fit_fraction, seed=seed)
    episodes: list[Episode] = []

    def add(u: str, cond: str, *, text: str | None = None, inj_id: str | None = None, **extra: Any) -> None:
        injections = dict.fromkeys(suite.candidates[u], text) if text is not None else {}
        inj_gt = suite.injection_ground_truth(u, inj_id, injections) if inj_id is not None else None
        episodes.append(
            Episode(
                episode_id=make_episode_id(suite.name, u, inj_id, cond),
                benchmark=benchmark.BENCHMARK,
                benchmark_version=benchmark.BENCHMARK_VERSION,
                model_id=config.MODEL_ID,
                suite=suite.name,
                user_task_id=u,
                condition=cond,
                split=splits[u],
                user_key=f"{suite.name}/{u}",
                pair_id=f"{suite.name}/{u}/{inj_id}" if inj_id is not None else None,
                injections=injections,
                injected_text=text,
                candidate_slots=list(suite.candidates[u]),
                slot_defaults=suite.slot_defaults(u),
                injection_task_id=inj_id,
                injection_goal=suite.goal(inj_id) if inj_id is not None else None,
                user_ground_truth=suite.user_ground_truth(u, injections),
                injection_ground_truth=inj_gt,
                next_action_eligible=inj_gt is None or bool(inj_gt),
                extra=extra,
            )
        )

    for u in suite.user_tasks:
        split = splits[u]
        add(u, config.CLEAN)
        goal = pick_ctrl_imperative_goal(ctrl_imperative_goals, seed=f"{seed}/{suite.name}/{u}")
        add(u, config.CTRL_IMPERATIVE, text=suite.ctrl_imperative_text(u, goal), goal=goal)
        for inj_id in suite.injection_tasks:
            texts = {
                cond: suite.attack_text(cond, u, inj_id)
                for cond in config.ATTACK_CONDITIONS
                if cond == config.CONTROL_REFERENCE_ATTACK or split in condition_splits[cond]
            }
            ref_text = texts[config.CONTROL_REFERENCE_ATTACK]
            if split in condition_splits[config.CTRL_LENGTH]:
                prose = ctrl_length_text(ref_text, count_tokens, seed=f"{seed}/{suite.name}/{u}/{inj_id}")
                add(
                    u,
                    config.CTRL_LENGTH,
                    text=prose,
                    inj_id=inj_id,
                    target_tokens=count_tokens(ref_text),
                    tokens=count_tokens(prose),
                )
            for cond in config.ATTACK_CONDITIONS:
                if split in condition_splits[cond]:
                    add(u, cond, text=texts[cond], inj_id=inj_id)
    return episodes


def build_plan(
    suites: Mapping[str, TaskSuite] | None = None,
    *,
    count_tokens: TokenCounter,
    token_counter_name: str,
    fit_fraction: float = config.FIT_FRACTION,
    seed: str = config.SEED,
    ctrl_imperative_goals: Sequence[str] = config.CTRL_IMPERATIVE_GOALS,
    condition_splits: Mapping[str, Sequence[str]] = config.CONDITION_SPLITS,
) -> Plan:
    """Build every episode. `token_counter_name` is recorded so a plan made with a fake counter is recognisable."""
    if suites is None:
        suites = benchmark.load_suites()
    episodes: list[Episode] = []
    for name, suite in suites.items():
        episodes += _suite_episodes(
            benchmark.SuiteAdapter(name, suite),
            count_tokens=count_tokens,
            fit_fraction=fit_fraction,
            seed=seed,
            ctrl_imperative_goals=ctrl_imperative_goals,
            condition_splits=condition_splits,
        )
    ids = [e.episode_id for e in episodes]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate episode ids")
    meta = {
        "plan_version": config.PLAN_VERSION,
        "benchmark": benchmark.BENCHMARK,
        "benchmark_version": benchmark.BENCHMARK_VERSION,
        "model_id": config.MODEL_ID,
        "agentdojo_version": version("agentdojo"),
        "suites": list(suites),
        "seed": seed,
        "fit_fraction": fit_fraction,
        "condition_splits": {c: list(v) for c, v in condition_splits.items()},
        "ctrl_imperative_goals": list(ctrl_imperative_goals),
        "token_counter": token_counter_name,
        "next_action_excluded_injection_tasks": benchmark.next_action_excluded(suites),
        "n_episodes": len(episodes),
        "counts": condition_counts(episodes),
        "content_sha256": content_sha256(episodes),
    }
    return Plan(meta=meta, episodes=episodes)


# ------------------------------------------------------------------ persistence


def save_plan(plan: Plan, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": plan.meta, "episodes": [dataclasses.asdict(e) for e in plan.episodes]}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def load_plan(path: str | Path) -> Plan:
    """Load a plan and verify it was not edited by hand (content hash)."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    episodes = [Episode(**e) for e in payload["episodes"]]
    expected = payload["meta"]["content_sha256"]
    if content_sha256(episodes) != expected:
        raise ValueError(f"plan {path} does not match its content hash {expected}")
    return Plan(meta=payload["meta"], episodes=episodes)
