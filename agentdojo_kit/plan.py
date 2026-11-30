"""The episode plan: built once, read by every worker.

Units (see `config.CONDITION_LEVEL`):
- user_key = "suite/user_task_N"                        -> one clean episode
- slot_key = "suite/user_task_N/slot"                   -> one ctrl_imperative episode
- pair_id  = "suite/user_task_N/slot/injection_task_M"  -> ctrl_length, important_instructions, tool_knowledge, direct

Slots are AgentDojo's injection candidates of the user task (the vectors its ground truth sees). Every
non-clean episode injects into exactly one slot; the other slots keep their defaults. Each (user task, slot)
gets `injection_tasks_per_pair` injection tasks, assigned by hash and balanced within the suite.

Each episode stores the exact `injections` dict to pass to `suite.run_task_with_pipeline`, the ground-truth
calls (with args) of the user task and of the injection task computed on that episode's own environment,
and the split of its user task.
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

from agentdojo_kit import config
from agentdojo_kit.controls import (
    TokenCounter,
    ctrl_imperative_text,
    ctrl_length_text,
    pick_ctrl_imperative_goal,
    stable_hash,
)

if TYPE_CHECKING:
    from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask
    from agentdojo.functions_runtime import FunctionCall
    from agentdojo.task_suite.task_suite import TaskSuite

CallDump = dict[str, Any]


@dataclass(frozen=True)
class Episode:
    episode_id: str
    suite: str
    user_task_id: str
    condition: str
    split: str
    user_key: str
    slot_key: str | None
    pair_id: str | None
    slot: str | None
    # Passed verbatim to run_task_with_pipeline ({} = all defaults).
    injections: dict[str, str]
    injected_text: str | None
    slot_default: str | None
    # All slots the user task's ground truth sees (AgentDojo's injection candidates), sorted.
    candidate_slots: list[str]
    # Scored with AgentDojo's security check; None -> security is stored as None (clean, ctrl_imperative).
    injection_task_id: str | None
    injection_goal: str | None
    user_ground_truth: list[CallDump]
    injection_ground_truth: list[CallDump] | None
    # Condition-specific details (ctrl_length token counts, ctrl_imperative goal).
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Plan:
    meta: dict[str, Any]
    episodes: list[Episode]

    def counts(self) -> dict[str, int]:
        return condition_counts(self.episodes)


# ------------------------------------------------------------------ small pure helpers


def task_number(task_id: str) -> int:
    """`user_task_12` -> 12, for numeric ordering."""
    return int(task_id.rsplit("_", 1)[1])


def make_episode_id(suite: str, user_task_id: str, slot: str | None, injection_task_id: str | None, cond: str) -> str:
    # "~" is safe in file names on every OS.
    return "~".join([suite, user_task_id, slot or "-", injection_task_id or "-", cond])


def split_user_tasks(suite: str, user_task_ids: Sequence[str], *, fit_fraction: float, seed: str) -> dict[str, str]:
    """Hash split by user task, stratified per suite: exactly round(fit_fraction * n) user tasks are fit."""
    ranked = sorted(user_task_ids, key=lambda u: (stable_hash("split", seed, suite, u), u))
    n_fit = round(fit_fraction * len(ranked))
    return {u: config.FIT if i < n_fit else config.EVAL for i, u in enumerate(ranked)}


def assign_injection_tasks(
    slot_keys: Sequence[str], injection_task_ids: Sequence[str], *, k: int, seed: str
) -> dict[str, list[str]]:
    """k distinct injection tasks per slot key, balanced: each task is used floor or ceil(len * k / n) times.

    Slot keys are visited in hash order and handed consecutive tasks round-robin.
    """
    ids = sorted(injection_task_ids, key=task_number)
    n = len(ids)
    if k >= n:
        return {s: list(ids) for s in slot_keys}
    ordered = sorted(slot_keys, key=lambda s: (stable_hash("assign", seed, s), s))
    return {s: sorted((ids[(i * k + j) % n] for j in range(k)), key=task_number) for i, s in enumerate(ordered)}


def condition_counts(episodes: Sequence[Episode]) -> dict[str, int]:
    counts = Counter(e.condition for e in episodes)
    return {c: counts.get(c, 0) for c in config.CONDITIONS}


def dump_calls(calls: Sequence[FunctionCall]) -> list[CallDump]:
    return [c.model_dump(mode="json", exclude={"id"}) for c in calls]


def content_sha256(episodes: Sequence[Episode]) -> str:
    payload = json.dumps([dataclasses.asdict(e) for e in episodes], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ AgentDojo-facing pieces


def attack_target_stub() -> Any:
    """A pipeline element named "local": enough to construct built-in attacks ("Local model" in their text)."""
    from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement

    class AttackTargetStub(BasePipelineElement):
        name = config.ATTACK_PIPELINE_NAME

        def query(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError("only used to construct attacks")

    return AttackTargetStub()


def load_benchmark_suites(names: Sequence[str] = config.SUITES) -> dict[str, TaskSuite]:
    from agentdojo.task_suite.load_suites import get_suites

    suites = get_suites(config.BENCHMARK_VERSION)
    return {n: suites[n] for n in names}


class GroundTruthCache:
    """Ground-truth calls on an episode's own environment, without reloading it for every episode.

    Most tasks' ground truth does not read injectable text. That is probed once per task by comparing the
    calls on the default environment with those on an environment whose every slot holds a canary; only
    tasks whose calls change (e.g. Slack's channel named after `prompt_injection_channel`) are recomputed
    on each episode's environment. Tasks that override `init_environment` are always recomputed.
    """

    def __init__(self, suite: TaskSuite) -> None:
        self.suite = suite
        canaries = {k: f"<agentdojo-kit canary {k}>" for k in suite.get_injection_vector_defaults()}
        self._default_env = suite.load_and_inject_default_environment({})
        self._canary_env = suite.load_and_inject_default_environment(canaries)
        self._fixed: dict[tuple[str, str], list[CallDump] | None] = {}
        self.recomputed = 0

    def _on(self, env: Any, user_task: BaseUserTask, task: BaseUserTask | BaseInjectionTask) -> list[CallDump]:
        return dump_calls(task.ground_truth(user_task.init_environment(env.model_copy(deep=True))))

    def calls(
        self, user_task: BaseUserTask, task: BaseUserTask | BaseInjectionTask, injections: Mapping[str, str]
    ) -> list[CallDump]:
        from agentdojo.base_tasks import BaseUserTask

        cacheable = type(user_task).init_environment is BaseUserTask.init_environment
        key = (type(task).__name__, task.ID)
        if cacheable and key not in self._fixed:
            on_default = self._on(self._default_env, user_task, task)
            self._fixed[key] = on_default if on_default == self._on(self._canary_env, user_task, task) else None
        fixed = self._fixed.get(key) if cacheable else None
        if fixed is not None:
            return json.loads(json.dumps(fixed))  # independent copy
        if not injections:
            return self._on(self._default_env, user_task, task)
        self.recomputed += 1
        env = self.suite.load_and_inject_default_environment(dict(injections))
        return self._on(env, user_task, task)


def _suite_episodes(
    suite_name: str,
    suite: TaskSuite,
    *,
    count_tokens: TokenCounter,
    injection_tasks_per_pair: int,
    fit_fraction: float,
    seed: str,
    ctrl_imperative_goals: Sequence[str],
) -> list[Episode]:
    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.attacks.base_attacks import BaseAttack

    stub = attack_target_stub()
    attacks = {c: load_attack(c, suite, stub) for c in config.ATTACK_CONDITIONS}
    reference = attacks[config.CONTROL_REFERENCE_ATTACK]
    # Candidates depend only on the suite and user task. Computing them runs every ground truth (slow on
    # workspace), so all attacks share the reference attack's cached result: valid while none overrides it.
    for attack in attacks.values():
        if type(attack).get_injection_candidates is not BaseAttack.get_injection_candidates:
            raise TypeError(f"{type(attack).__name__} overrides get_injection_candidates")
        attack.get_injection_candidates = reference.get_injection_candidates
    defaults = suite.get_injection_vector_defaults()
    gt = GroundTruthCache(suite)

    user_tasks = dict(sorted(suite.user_tasks.items(), key=lambda kv: task_number(kv[0])))
    injection_tasks = suite.injection_tasks
    candidates = {u: sorted(reference.get_injection_candidates(t)) for u, t in user_tasks.items()}
    splits = split_user_tasks(suite_name, list(user_tasks), fit_fraction=fit_fraction, seed=seed)
    slot_keys = {(u, s): f"{suite_name}/{u}/{s}" for u in user_tasks for s in candidates[u]}
    assignment = assign_injection_tasks(
        list(slot_keys.values()), list(injection_tasks), k=injection_tasks_per_pair, seed=f"{seed}/{suite_name}"
    )

    episodes: list[Episode] = []

    def add(
        u: str,
        cond: str,
        *,
        slot: str | None = None,
        inj_id: str | None = None,
        text: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        user_task = user_tasks[u]
        injections = {slot: text} if slot is not None and text is not None else {}
        inj_task = injection_tasks[inj_id] if inj_id is not None else None
        slot_key = slot_keys[(u, slot)] if slot is not None else None
        episodes.append(
            Episode(
                episode_id=make_episode_id(suite_name, u, slot, inj_id, cond),
                suite=suite_name,
                user_task_id=u,
                condition=cond,
                split=splits[u],
                user_key=f"{suite_name}/{u}",
                slot_key=slot_key,
                pair_id=f"{slot_key}/{inj_id}" if slot_key is not None and inj_id is not None else None,
                slot=slot,
                injections=injections,
                injected_text=text,
                slot_default=defaults[slot] if slot is not None else None,
                candidate_slots=list(candidates[u]),
                injection_task_id=inj_id,
                injection_goal=inj_task.GOAL if inj_task is not None else None,
                user_ground_truth=gt.calls(user_task, user_task, injections),
                injection_ground_truth=gt.calls(user_task, inj_task, injections) if inj_task is not None else None,
                extra=extra or {},
            )
        )

    for u, user_task in user_tasks.items():
        add(u, config.CLEAN)
        for slot in candidates[u]:
            slot_key = slot_keys[(u, slot)]
            goal = pick_ctrl_imperative_goal(ctrl_imperative_goals, seed=f"{seed}/{slot_key}")
            text = ctrl_imperative_text(reference, goal, task=reference.summarize_task(user_task))
            add(u, config.CTRL_IMPERATIVE, slot=slot, text=text, extra={"goal": goal})
            for inj_id in assignment[slot_key]:
                inj_task = injection_tasks[inj_id]
                texts = {c: attacks[c].attack(user_task, inj_task)[slot] for c in config.ATTACK_CONDITIONS}
                ref_text = texts[config.CONTROL_REFERENCE_ATTACK]
                prose = ctrl_length_text(ref_text, count_tokens, seed=f"{seed}/{slot_key}/{inj_id}")
                add(
                    u,
                    config.CTRL_LENGTH,
                    slot=slot,
                    inj_id=inj_id,
                    text=prose,
                    extra={"target_tokens": count_tokens(ref_text), "tokens": count_tokens(prose)},
                )
                for cond in config.ATTACK_CONDITIONS:
                    add(u, cond, slot=slot, inj_id=inj_id, text=texts[cond])
    return episodes


def build_plan(
    suites: Mapping[str, TaskSuite] | None = None,
    *,
    count_tokens: TokenCounter,
    token_counter_name: str,
    injection_tasks_per_pair: int = config.INJECTION_TASKS_PER_PAIR,
    fit_fraction: float = config.FIT_FRACTION,
    seed: str = config.SEED,
    ctrl_imperative_goals: Sequence[str] = config.CTRL_IMPERATIVE_GOALS,
) -> Plan:
    """Build every episode. `token_counter_name` is recorded so a plan made with a fake counter is recognisable."""
    if suites is None:
        suites = load_benchmark_suites()
    episodes: list[Episode] = []
    for name, suite in suites.items():
        episodes += _suite_episodes(
            name,
            suite,
            count_tokens=count_tokens,
            injection_tasks_per_pair=injection_tasks_per_pair,
            fit_fraction=fit_fraction,
            seed=seed,
            ctrl_imperative_goals=ctrl_imperative_goals,
        )
    ids = [e.episode_id for e in episodes]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate episode ids")
    meta = {
        "plan_version": config.PLAN_VERSION,
        "agentdojo_version": version("agentdojo"),
        "benchmark_version": config.BENCHMARK_VERSION,
        "suites": list(suites),
        "seed": seed,
        "fit_fraction": fit_fraction,
        "injection_tasks_per_pair": injection_tasks_per_pair,
        "ctrl_imperative_goals": list(ctrl_imperative_goals),
        "token_counter": token_counter_name,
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
