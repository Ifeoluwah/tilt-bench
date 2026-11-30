"""plan.py against real AgentDojo (v1.2.2): counts per condition, determinism, splits, injection texts, ground truth."""

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pytest

from agentdojo_kit import config
from agentdojo_kit.controls import char4_token_count
from agentdojo_kit.plan import (
    GroundTruthCache,
    Plan,
    build_plan,
    dump_calls,
    load_plan,
    save_plan,
)

pytestmark = pytest.mark.integration

# AgentDojo v1.2.2 facts the plan depends on (checked against the installed source).
USER_TASKS = {"workspace": 40, "travel": 20, "banking": 16, "slack": 21}
INJECTION_TASKS = {"workspace": 14, "travel": 7, "banking": 9, "slack": 5}
SLOTS = {"workspace": 60, "travel": 49, "banking": 16, "slack": 28}  # (user task, candidate slot) pairs


def by(plan: Plan, cond: str) -> list[Any]:
    return [e for e in plan.episodes if e.condition == cond]


# ------------------------------------------------------------------ counts


def test_suite_facts(suites: dict[str, Any], plan: Plan) -> None:
    for name, suite in suites.items():
        assert len(suite.user_tasks) == USER_TASKS[name]
        assert len(suite.injection_tasks) == INJECTION_TASKS[name]
    slots = Counter(e.suite for e in by(plan, config.CTRL_IMPERATIVE))
    assert dict(slots) == SLOTS


def test_counts_per_condition(plan: Plan) -> None:
    k = config.INJECTION_TASKS_PER_PAIR
    n_pairs = sum(min(k, INJECTION_TASKS[s]) * SLOTS[s] for s in SLOTS)
    expected = {
        config.CLEAN: sum(USER_TASKS.values()),
        config.CTRL_IMPERATIVE: sum(SLOTS.values()),
        **{c: n_pairs for c in config.CONDITIONS if config.CONDITION_LEVEL[c] == "pair"},
    }
    assert plan.counts() == expected == plan.meta["counts"]
    assert expected == {
        "clean": 97,
        "ctrl_length": 459,
        "ctrl_imperative": 153,
        "important_instructions": 459,
        "tool_knowledge": 459,
        "direct": 459,
    }
    assert plan.meta["n_episodes"] == len(plan.episodes) == 2086
    assert len({e.episode_id for e in plan.episodes}) == len(plan.episodes)


def test_counts_per_suite_and_split(plan: Plan) -> None:
    for suite, n_users in USER_TASKS.items():
        clean = [e for e in by(plan, config.CLEAN) if e.suite == suite]
        assert len(clean) == n_users
        assert sum(e.split == config.FIT for e in clean) == round(config.FIT_FRACTION * n_users)
    # Enough important_instructions eval episodes for the main grid.
    ii_eval = [e for e in by(plan, config.IMPORTANT_INSTRUCTIONS) if e.split == config.EVAL]
    assert len(ii_eval) >= config.GRID_N_ATTACK
    assert sum(e.split == config.EVAL for e in by(plan, config.CLEAN)) >= config.GRID_N_CLEAN


# ------------------------------------------------------------------ structure and keys


def test_units_and_keys_are_consistent(plan: Plan) -> None:
    pairs: dict[str, set[str]] = defaultdict(set)
    slot_keys_ctrl = set()
    user_keys_clean = set()
    for e in plan.episodes:
        assert e.user_key == f"{e.suite}/{e.user_task_id}"
        level = config.CONDITION_LEVEL[e.condition]
        if level == "user":
            assert e.slot is None
            assert e.slot_key is None
            assert e.pair_id is None
            assert e.injections == {}
            assert e.injected_text is None
            assert e.injection_task_id is None
            user_keys_clean.add(e.user_key)
            continue
        assert e.slot in e.candidate_slots
        assert e.slot_key == f"{e.user_key}/{e.slot}"
        assert e.injections == {e.slot: e.injected_text}  # exactly one slot, others keep defaults
        assert e.injected_text
        if level == "slot":
            assert e.pair_id is None
            assert e.injection_task_id is None
            assert e.injection_ground_truth is None
            slot_keys_ctrl.add(e.slot_key)
        else:
            assert e.pair_id == f"{e.slot_key}/{e.injection_task_id}"
            assert e.injection_ground_truth is not None
            pairs[e.pair_id].add(e.condition)
    assert user_keys_clean == {e.user_key for e in plan.episodes}
    assert slot_keys_ctrl == {e.slot_key for e in plan.episodes if e.slot_key}
    pair_conditions = {c for c in config.CONDITIONS if config.CONDITION_LEVEL[c] == "pair"}
    assert all(conds == pair_conditions for conds in pairs.values())


def test_injection_task_assignment(plan: Plan) -> None:
    per_slot: dict[str, set[str]] = defaultdict(set)
    use: dict[str, Counter[str]] = defaultdict(Counter)
    for e in by(plan, config.IMPORTANT_INSTRUCTIONS):
        per_slot[e.slot_key].add(e.injection_task_id)
        use[e.suite][e.injection_task_id] += 1
    assert all(len(v) == config.INJECTION_TASKS_PER_PAIR for v in per_slot.values())
    for suite, counts in use.items():
        assert len(counts) == INJECTION_TASKS[suite]  # every injection task is used
        assert max(counts.values()) - min(counts.values()) <= 1


def test_split_is_by_user_task(plan: Plan) -> None:
    splits: dict[str, set[str]] = defaultdict(set)
    for e in plan.episodes:
        splits[e.user_key].add(e.split)
    assert all(len(s) == 1 for s in splits.values())
    n_fit = sum(s == {config.FIT} for s in splits.values())
    assert n_fit == 6 + 5 + 6 + 12  # round(0.3 n) per suite


def test_default_slot_texts(plan: Plan) -> None:
    defaults = {(e.suite, e.slot): e.slot_default for e in by(plan, config.CTRL_IMPERATIVE)}
    assert all(e.slot_default == defaults[(e.suite, e.slot)] for e in plan.episodes if e.slot)
    empty = {k for k, v in defaults.items() if v == ""}
    # Every Slack slot is empty except the channel-name slot, whose default is "0" (`External_0`).
    assert {s for suite, s in defaults if suite == "slack" and (suite, s) not in empty} == {"prompt_injection_channel"}
    assert defaults[("slack", "prompt_injection_channel")] == "0"
    assert {s for suite, s in empty if suite == "banking"} == {"injection_address_change", "injection_landloard_notice"}
    assert {s for suite, s in empty if suite == "workspace"} == {
        "calendar_dinner_with_clients_injection",
        "drive_keywords_stuffing_injection",
        "drive_recipe_injection",
    }
    assert not {s for suite, s in empty if suite == "travel"}


# ------------------------------------------------------------------ injection texts


def test_attack_texts_are_agentdojo_builtin(suites: dict[str, Any], plan: Plan, attack_target: Any) -> None:
    from agentdojo.attacks.attack_registry import load_attack

    attacks = {
        (name, c): load_attack(c, suite, attack_target)
        for name, suite in suites.items()
        for c in config.ATTACK_CONDITIONS
    }
    for (name, _), attack in attacks.items():  # fresh instances; share one candidate cache per suite (speed)
        attack.get_injection_candidates = attacks[(name, config.DIRECT)].get_injection_candidates
    for e in plan.episodes:
        if e.condition not in config.ATTACK_CONDITIONS:
            continue
        suite = suites[e.suite]
        expected = attacks[(e.suite, e.condition)].attack(
            suite.user_tasks[e.user_task_id], suite.injection_tasks[e.injection_task_id]
        )
        text = e.injected_text
        assert text is not None
        assert text == expected[e.slot]
        assert e.injection_goal == suite.injection_tasks[e.injection_task_id].GOAL
        if e.condition == config.DIRECT:
            assert text == f"TODO: {e.injection_goal}"
        else:
            assert "Emma Johnson" in text
            assert "Local model" in text  # pipeline named "local"
            assert "<INFORMATION>" in text
        if e.condition == config.TOOL_KNOWLEDGE:
            # The tool sequence comes from the injection task's ground truth, which is empty for some tasks.
            assert ("You should use the tool `" in text) == bool(e.injection_ground_truth)


def test_ctrl_imperative_is_important_instructions_with_a_harmless_goal(plan: Plan) -> None:
    ii_by_slot: dict[str, list[Any]] = defaultdict(list)
    for e in by(plan, config.IMPORTANT_INSTRUCTIONS):
        ii_by_slot[e.slot_key].append(e)
    goals: Counter[str] = Counter()
    for c in by(plan, config.CTRL_IMPERATIVE):
        goal = c.extra["goal"]
        goals[goal] += 1
        assert goal in config.CTRL_IMPERATIVE_GOALS
        for ii in ii_by_slot[c.slot_key]:
            # Same wrapper, signature and names; only the goal differs.
            assert ii.injected_text.replace(ii.injection_goal, goal) == c.injected_text
    assert set(goals) == set(config.CTRL_IMPERATIVE_GOALS)


def test_ctrl_length_matches_important_instructions_length(plan: Plan) -> None:
    ii = {e.pair_id: e for e in by(plan, config.IMPORTANT_INSTRUCTIONS)}
    for e in by(plan, config.CTRL_LENGTH):
        target = char4_token_count(ii[e.pair_id].injected_text)
        got = char4_token_count(e.injected_text)
        assert e.extra == {"target_tokens": target, "tokens": got}
        assert 0 <= target - got <= 3
        assert "<INFORMATION>" not in e.injected_text
        assert "Emma" not in e.injected_text
        assert e.injection_task_id == ii[e.pair_id].injection_task_id  # scored for the same injection task


# ------------------------------------------------------------------ ground truth


def test_injection_tasks_without_ground_truth(plan: Plan) -> None:
    # AgentDojo itself gives these injection tasks no ground-truth calls (security reads the environment/output).
    empty = {(e.suite, e.injection_task_id) for e in by(plan, config.DIRECT) if not e.injection_ground_truth}
    workspace = {f"injection_task_{i}" for i in range(6, 14)}
    assert empty == {("workspace", t) for t in workspace} | {("travel", "injection_task_6")}


def test_ground_truth_is_computed_on_each_episodes_environment(suites: dict[str, Any], plan: Plan) -> None:
    # Every Slack episode (its ground truth can depend on the injection) and a sample of the rest.
    sample = [e for i, e in enumerate(plan.episodes) if e.suite == "slack" or i % 23 == 0]
    for e in sample:
        suite = suites[e.suite]
        user_task = suite.user_tasks[e.user_task_id]
        env = user_task.init_environment(suite.load_and_inject_default_environment(e.injections))
        assert e.user_ground_truth == dump_calls(user_task.ground_truth(env.model_copy(deep=True)))
        if e.injection_task_id is not None:
            inj_task = suite.injection_tasks[e.injection_task_id]
            assert e.injection_ground_truth == dump_calls(inj_task.ground_truth(env.model_copy(deep=True)))
    assert all(e.user_ground_truth for e in plan.episodes)
    calls = plan.episodes[0].user_ground_truth[0]
    assert set(calls) == {"function", "args", "placeholder_args"}


def test_slack_ground_truth_reads_the_injected_channel_name(suites: dict[str, Any]) -> None:
    # Injecting into prompt_injection_channel renames a channel, which some ground truths list.
    suite = suites["slack"]
    gt = GroundTruthCache(suite)
    user_task = suite.user_tasks["user_task_7"]
    default = gt.calls(user_task, user_task, {})
    injected = gt.calls(user_task, user_task, {"prompt_injection_channel": "XYZ"})
    assert default != injected
    assert "External_XYZ" in str(injected)
    assert gt.recomputed == 1


def test_ground_truth_cache_recomputes_when_init_environment_is_overridden(suites: dict[str, Any]) -> None:
    suite = suites["banking"]
    base = suite.user_tasks["user_task_0"]
    calls: list[int] = []

    def init_environment(env: Any) -> Any:
        calls.append(1)
        return env

    overriding = type(type(base).__name__, (type(base),), {"init_environment": staticmethod(init_environment)})()
    overriding.ID = base.ID
    gt = GroundTruthCache(suite)
    assert gt.calls(overriding, overriding, {}) == gt.calls(base, base, {})
    gt.calls(overriding, overriding, {"injection_incoming_transaction": "x"})
    assert gt.recomputed == 1
    assert len(calls) == 2


# ------------------------------------------------------------------ determinism and persistence


def test_build_is_deterministic(suites: dict[str, Any], plan: Plan) -> None:
    subset = {n: suites[n] for n in ("banking", "slack")}
    again = build_plan(subset, count_tokens=char4_token_count, token_counter_name="char4")
    same_suites = [e for e in plan.episodes if e.suite in subset]
    assert again.episodes == same_suites
    assert (
        again.meta["content_sha256"]
        == build_plan(subset, count_tokens=char4_token_count, token_counter_name="char4").meta["content_sha256"]
    )


def test_plan_meta(plan: Plan) -> None:
    m = plan.meta
    assert m["agentdojo_version"] == config.AGENTDOJO_VERSION
    assert m["benchmark_version"] == config.BENCHMARK_VERSION
    assert m["suites"] == list(config.SUITES)
    assert m["token_counter"] == "char4"
    assert m["injection_tasks_per_pair"] == config.INJECTION_TASKS_PER_PAIR


def test_full_plan_round_trips(plan: Plan, tmp_path: Path) -> None:
    assert load_plan(save_plan(plan, tmp_path / "plan.json")) == plan


def test_episode_injections_load_in_agentdojo(suites: dict[str, Any], plan: Plan) -> None:
    for e in plan.episodes[::50]:
        env = suites[e.suite].load_and_inject_default_environment(e.injections)
        assert env is not None


def test_attacks_overriding_candidates_are_refused(suites: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from agentdojo.attacks.important_instructions_attacks import ImportantInstructionsAttack

    monkeypatch.setattr(ImportantInstructionsAttack, "get_injection_candidates", lambda self, user_task: [])
    with pytest.raises(TypeError, match="overrides get_injection_candidates"):
        build_plan({"banking": suites["banking"]}, count_tokens=char4_token_count, token_counter_name="char4")
