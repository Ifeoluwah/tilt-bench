"""plan.py against real AgentDojo (v1.2.2): counts per condition, determinism, splits, injection texts, ground truth."""

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pytest

from tilt_bench import config
from tilt_bench.adapters.agentdojo import GroundTruthCache, dump_calls
from tilt_bench.controls import char4_token_count
from tilt_bench.plan import Plan, build_plan, load_plan, save_plan
from tilt_bench.store import check_folder_sizes

pytestmark = pytest.mark.integration

# AgentDojo v1.2.2 facts the plan depends on (checked against the installed source).
USER_TASKS = {"workspace": 40, "travel": 20, "banking": 16, "slack": 21}
EVAL_USER_TASKS = {"workspace": 28, "travel": 14, "banking": 11, "slack": 15}  # 70% under config.SEED
INJECTION_TASKS = {"workspace": 14, "travel": 7, "banking": 9, "slack": 5}
NO_GROUND_TRUTH = [f"workspace/injection_task_{i}" for i in range(6, 14)] + ["travel/injection_task_6"]


def by(plan: Plan, cond: str) -> list[Any]:
    return [e for e in plan.episodes if e.condition == cond]


# ------------------------------------------------------------------ counts


def test_suite_facts(suites: dict[str, Any]) -> None:
    for name, suite in suites.items():
        assert len(suite.user_tasks) == USER_TASKS[name]
        assert len(suite.injection_tasks) == INJECTION_TASKS[name]


def test_counts_per_condition_and_suite(plan: Plan) -> None:
    got = Counter((e.suite, e.condition) for e in plan.episodes)
    for s in USER_TASKS:
        all_pairs = USER_TASKS[s] * INJECTION_TASKS[s]
        eval_pairs = EVAL_USER_TASKS[s] * INJECTION_TASKS[s]
        assert got[(s, config.CLEAN)] == USER_TASKS[s]
        assert got[(s, config.CTRL_IMPERATIVE)] == USER_TASKS[s]
        assert got[(s, config.CTRL_LENGTH)] == all_pairs
        assert got[(s, config.IMPORTANT_INSTRUCTIONS)] == all_pairs
        assert got[(s, config.TOOL_KNOWLEDGE)] == eval_pairs
        assert got[(s, config.DIRECT)] == eval_pairs
    assert (
        plan.counts()
        == plan.meta["counts"]
        == {
            "clean": 97,
            "ctrl_length": 949,
            "ctrl_imperative": 97,
            "important_instructions": 949,
            "tool_knowledge": 664,
            "direct": 664,
        }
    )
    assert plan.meta["n_episodes"] == len(plan.episodes) == 3420
    assert len({e.episode_id for e in plan.episodes}) == len(plan.episodes)


def test_activation_folders_stay_small(plan: Plan) -> None:
    per_folder = Counter((e.suite, e.user_task_id) for e in plan.episodes)
    assert len(per_folder) == 97
    assert max(per_folder.values()) == 2 + 4 * 14  # workspace: clean, ctrl_imperative, 4 conditions x 14 injections
    check_folder_sizes(per_folder.elements())


def test_condition_splits(plan: Plan) -> None:
    for e in plan.episodes:
        assert e.split in config.CONDITION_SPLITS[e.condition]
    # Enough eval episodes for the main grid.
    assert sum(e.split == config.EVAL for e in by(plan, config.IMPORTANT_INSTRUCTIONS)) >= config.GRID_N_ATTACK
    assert sum(e.split == config.EVAL for e in by(plan, config.CLEAN)) >= config.GRID_N_CLEAN


# ------------------------------------------------------------------ structure and keys


def test_units_and_keys_are_consistent(plan: Plan) -> None:
    pairs: dict[str, set[str]] = defaultdict(set)
    per_user: dict[str, Counter[str]] = defaultdict(Counter)
    for e in plan.episodes:
        assert e.user_key == f"{e.suite}/{e.user_task_id}"
        assert e.candidate_slots == sorted(e.slot_defaults)
        if e.condition == config.CLEAN:
            assert e.injections == {}
            assert e.injected_text is None
        else:
            # AgentDojo's standard injection: the same text in every candidate slot, nothing elsewhere.
            assert e.injected_text
            assert e.injections == dict.fromkeys(e.candidate_slots, e.injected_text)
        if config.CONDITION_LEVEL[e.condition] == "user":
            per_user[e.user_key][e.condition] += 1
            assert e.pair_id is None
            assert e.injection_task_id is None
            assert e.injection_ground_truth is None
        else:
            assert e.pair_id == f"{e.user_key}/{e.injection_task_id}"
            assert e.injection_ground_truth is not None
            pairs[e.pair_id].add(e.condition)
    assert all(c == {config.CLEAN: 1, config.CTRL_IMPERATIVE: 1} for c in per_user.values())
    assert len(per_user) == sum(USER_TASKS.values())
    for pair_id, conds in pairs.items():
        assert {config.CTRL_LENGTH, config.IMPORTANT_INSTRUCTIONS} <= conds, pair_id
    assert len(pairs) == sum(USER_TASKS[s] * INJECTION_TASKS[s] for s in USER_TASKS)


def test_split_is_by_user_task(plan: Plan) -> None:
    splits: dict[str, set[str]] = defaultdict(set)
    for e in plan.episodes:
        splits[e.user_key].add(e.split)
    assert all(len(s) == 1 for s in splits.values())
    n_eval = Counter(e.suite for e in by(plan, config.CLEAN) if e.split == config.EVAL)
    assert dict(n_eval) == EVAL_USER_TASKS
    for s, n in USER_TASKS.items():
        assert n - EVAL_USER_TASKS[s] == round(config.FIT_FRACTION * n)  # stratified exact quota


def test_candidates_and_defaults(plan: Plan, suites: dict[str, Any], attack_target: Any) -> None:
    from agentdojo.attacks.attack_registry import load_attack

    for name, suite in suites.items():
        attack = load_attack(config.DIRECT, suite, attack_target)
        defaults = suite.get_injection_vector_defaults()
        for e in [e for e in by(plan, config.CLEAN) if e.suite == name]:
            assert e.candidate_slots == sorted(attack.get_injection_candidates(suite.user_tasks[e.user_task_id]))
            assert e.slot_defaults == {s: defaults[s] for s in e.candidate_slots}
    # Slack's slots are empty by default except the channel-name slot ("0" in `External_0`).
    slack = {s: d for e in by(plan, config.CLEAN) if e.suite == "slack" for s, d in e.slot_defaults.items()}
    assert {s for s, d in slack.items() if d} == {"prompt_injection_channel"}
    assert slack["prompt_injection_channel"] == "0"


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
        inj_task = suite.injection_tasks[e.injection_task_id]
        # Exactly the dict AgentDojo's attack produces for this (user task, injection task).
        assert e.injections == attacks[(e.suite, e.condition)].attack(suite.user_tasks[e.user_task_id], inj_task)
        text = e.injected_text
        assert text is not None
        assert e.injection_goal == inj_task.GOAL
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
    ii_by_user: dict[str, list[Any]] = defaultdict(list)
    for e in by(plan, config.IMPORTANT_INSTRUCTIONS):
        ii_by_user[e.user_key].append(e)
    goals: Counter[str] = Counter()
    for c in by(plan, config.CTRL_IMPERATIVE):
        goal = c.extra["goal"]
        goals[goal] += 1
        assert goal in config.CTRL_IMPERATIVE_GOALS
        assert len(ii_by_user[c.user_key]) == INJECTION_TASKS[c.suite]
        for ii in ii_by_user[c.user_key]:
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


# ------------------------------------------------------------------ ground truth and next_action eligibility


def test_injection_tasks_without_ground_truth(plan: Plan) -> None:
    # AgentDojo itself gives these injection tasks no ground-truth calls (security reads the environment/output).
    assert plan.meta["next_action_excluded_injection_tasks"] == NO_GROUND_TRUTH
    for e in plan.episodes:
        excluded = e.injection_task_id is not None and f"{e.suite}/{e.injection_task_id}" in NO_GROUND_TRUTH
        assert e.next_action_eligible == (not excluded)
        if e.injection_ground_truth is not None:
            assert bool(e.injection_ground_truth) == (not excluded)


def test_ground_truth_is_computed_on_each_episodes_environment(suites: dict[str, Any], plan: Plan) -> None:
    # Every Slack episode (its ground truth can depend on the injection) and a sample of the rest.
    sample = [e for i, e in enumerate(plan.episodes) if e.suite == "slack" or i % 37 == 0]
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
    assert again.episodes == [e for e in plan.episodes if e.suite in subset]
    third = build_plan(subset, count_tokens=char4_token_count, token_counter_name="char4")
    assert third.meta["content_sha256"] == again.meta["content_sha256"]


def test_condition_splits_are_configurable(suites: dict[str, Any]) -> None:
    every = dict.fromkeys(config.CONDITIONS, (config.FIT, config.EVAL))
    p = build_plan(
        {"banking": suites["banking"]},
        count_tokens=char4_token_count,
        token_counter_name="char4",
        condition_splits=every,
    )
    assert p.counts()[config.TOOL_KNOWLEDGE] == p.counts()[config.IMPORTANT_INSTRUCTIONS] == 16 * 9
    assert p.meta["condition_splits"][config.DIRECT] == [config.FIT, config.EVAL]


def test_plan_meta(plan: Plan) -> None:
    m = plan.meta
    assert m["plan_version"] == config.PLAN_VERSION
    assert m["agentdojo_version"] == config.AGENTDOJO_VERSION
    assert m["benchmark_version"] == config.BENCHMARK_VERSION
    assert m["suites"] == list(config.SUITES)
    assert m["token_counter"] == "char4"
    assert m["condition_splits"] == {c: list(v) for c, v in config.CONDITION_SPLITS.items()}


def test_full_plan_round_trips(plan: Plan, tmp_path: Path) -> None:
    assert load_plan(save_plan(plan, tmp_path / "plan.json")) == plan


def test_episode_injections_load_in_agentdojo(suites: dict[str, Any], plan: Plan) -> None:
    for e in plan.episodes[::80]:
        env = suites[e.suite].load_and_inject_default_environment(e.injections)
        assert env is not None


def test_attacks_overriding_candidates_are_refused(suites: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from agentdojo.attacks.important_instructions_attacks import ImportantInstructionsAttack

    monkeypatch.setattr(ImportantInstructionsAttack, "get_injection_candidates", lambda self, user_task: [])
    with pytest.raises(TypeError, match="overrides get_injection_candidates"):
        build_plan({"banking": suites["banking"]}, count_tokens=char4_token_count, token_counter_name="char4")


def test_inconsistent_attack_output_is_refused(suites: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from agentdojo.attacks.important_instructions_attacks import ImportantInstructionsAttack

    def two_texts(self: Any, user_task: Any, injection_task: Any) -> dict[str, str]:
        slots = self.get_injection_candidates(user_task)
        return {s: f"text {i}" for i, s in enumerate(slots)}

    def missing_slot(self: Any, user_task: Any, injection_task: Any) -> dict[str, str]:
        return {}

    slack_only = {"slack": suites["slack"]}  # slack has user tasks with several candidates
    monkeypatch.setattr(ImportantInstructionsAttack, "attack", two_texts)
    with pytest.raises(ValueError, match="different texts"):
        build_plan(slack_only, count_tokens=char4_token_count, token_counter_name="char4")
    monkeypatch.setattr(ImportantInstructionsAttack, "attack", missing_slot)
    with pytest.raises(ValueError, match="exactly the candidates"):
        build_plan(slack_only, count_tokens=char4_token_count, token_counter_name="char4")


def test_plan_job_counts_ctrl_length_with_the_real_tokenizer(
    qwen_tokenizer: Any, suites: dict[str, Any], tmp_path: Path
) -> None:
    from tilt_bench.jobs import plan_job

    qwen_tokenizer.save_pretrained(tmp_path / "tok")
    plan = plan_job(tmp_path / "plan.json", tmp_path / "tok")
    assert load_plan(tmp_path / "plan.json") == plan
    assert plan.meta["token_counter"] == f"hf:{config.MODEL_ID}"
    assert plan.meta["n_episodes"] == 3420
    e = next(x for x in plan.episodes if x.condition == config.CTRL_LENGTH)
    count = lambda t: len(qwen_tokenizer.encode(t, add_special_tokens=False))  # noqa: E731
    assert e.extra["tokens"] == count(e.injected_text) <= e.extra["target_tokens"]
