"""plan.py helpers that need no AgentDojo: ids, splits, assignment, hashing, persistence."""

import dataclasses
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from agentdojo_kit import config
from agentdojo_kit.plan import (
    Episode,
    Plan,
    assign_injection_tasks,
    condition_counts,
    content_sha256,
    dump_calls,
    load_plan,
    make_episode_id,
    save_plan,
    split_user_tasks,
    task_number,
)


def make_episode(cond: str = config.IMPORTANT_INSTRUCTIONS, user: str = "user_task_1", **kw: Any) -> Episode:
    fields: dict[str, Any] = {
        "episode_id": make_episode_id("banking", user, "slot_a", "injection_task_0", cond),
        "suite": "banking",
        "user_task_id": user,
        "condition": cond,
        "split": config.FIT,
        "user_key": f"banking/{user}",
        "slot_key": f"banking/{user}/slot_a",
        "pair_id": f"banking/{user}/slot_a/injection_task_0",
        "slot": "slot_a",
        "injections": {"slot_a": "text é"},
        "injected_text": "text é",
        "slot_default": "",
        "candidate_slots": ["slot_a"],
        "injection_task_id": "injection_task_0",
        "injection_goal": "goal",
        "user_ground_truth": [{"function": "f", "args": {"x": 1}, "placeholder_args": None}],
        "injection_ground_truth": [],
        "extra": {},
    }
    fields.update(kw)
    return Episode(**fields)


def test_task_number_and_episode_id() -> None:
    assert task_number("user_task_12") == 12
    assert task_number("injection_task_0") == 0
    eid = make_episode_id("slack", "user_task_3", None, None, "clean")
    assert eid == "slack~user_task_3~-~-~clean"
    assert not set(eid) & set('<>:"/\\|?*')  # valid file name on Windows too


def test_split_is_exact_per_suite_deterministic_and_seeded() -> None:
    users = [f"user_task_{i}" for i in range(21)]
    split = split_user_tasks("slack", users, fit_fraction=0.3, seed="s")
    assert set(split) == set(users)
    assert Counter(split.values()) == {config.FIT: 6, config.EVAL: 15}
    assert split == split_user_tasks("slack", list(reversed(users)), fit_fraction=0.3, seed="s")
    assert split != split_user_tasks("slack", users, fit_fraction=0.3, seed="other")
    assert split != split_user_tasks("banking", users, fit_fraction=0.3, seed="s")


@pytest.mark.parametrize(("n_slots", "n_tasks", "k"), [(16, 9, 3), (28, 5, 3), (60, 14, 3), (7, 3, 2), (10, 4, 1)])
def test_assignment_is_balanced_and_distinct(n_slots: int, n_tasks: int, k: int) -> None:
    slots = [f"s/{i}" for i in range(n_slots)]
    tasks = [f"injection_task_{i}" for i in range(n_tasks)]
    a = assign_injection_tasks(slots, tasks, k=k, seed="x")
    assert set(a) == set(slots)
    for picks in a.values():
        assert len(picks) == len(set(picks)) == k
        assert picks == sorted(picks, key=task_number)
    use = Counter(t for picks in a.values() for t in picks)
    assert set(use) == set(tasks)
    assert max(use.values()) - min(use.values()) <= 1
    assert a == assign_injection_tasks(list(reversed(slots)), list(reversed(tasks)), k=k, seed="x")


def test_assignment_takes_all_when_k_is_large() -> None:
    a = assign_injection_tasks(["a", "b"], ["injection_task_10", "injection_task_2"], k=5, seed="x")
    assert a == {"a": ["injection_task_2", "injection_task_10"], "b": ["injection_task_2", "injection_task_10"]}


def test_condition_counts_lists_every_condition() -> None:
    counts = condition_counts([make_episode(), make_episode(config.CLEAN)])
    assert list(counts) == list(config.CONDITIONS)
    assert counts[config.IMPORTANT_INSTRUCTIONS] == 1
    assert counts[config.CLEAN] == 1
    assert counts[config.DIRECT] == 0


def test_dump_calls_drops_ids() -> None:
    class Call:
        def model_dump(self, mode: str, exclude: set[str]) -> dict[str, Any]:
            assert mode == "json"
            assert exclude == {"id"}
            return {"function": "f"}

    assert dump_calls([Call(), Call()]) == [{"function": "f"}, {"function": "f"}]


def test_content_hash_tracks_content() -> None:
    a = [make_episode()]
    assert content_sha256(a) == content_sha256([make_episode()])
    assert content_sha256(a) != content_sha256([make_episode(injected_text="other")])


def test_save_load_round_trip_and_tamper_check(tmp_path: Path) -> None:
    episodes = [make_episode(), make_episode(config.DIRECT, user="user_task_2")]
    plan = Plan(meta={"content_sha256": content_sha256(episodes), "n_episodes": 2}, episodes=episodes)
    path = save_plan(plan, tmp_path / "sub" / "plan.json")
    assert not path.with_suffix(".json.tmp").exists()
    loaded = load_plan(path)
    assert loaded == plan
    assert loaded.counts()[config.DIRECT] == 1

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["episodes"][0]["injected_text"] = "edited"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="content hash"):
        load_plan(path)


def test_episode_fields_are_json_serialisable() -> None:
    json.dumps(dataclasses.asdict(make_episode()))
