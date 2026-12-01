"""Runner, store, merge and report on REAL AgentDojo episodes, with the scripted stand-in engine.

Runs every banking and Slack episode (Slack's clean runs test inferred exposure) plus two user tasks of workspace and
travel, in two shards; then checks resumability, rows, activations, first exposure, labels, ASR and the report.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from standin import StandInEngine, obeys

from tilt_bench import config
from tilt_bench.jobs import merge, report, report_job, run_job
from tilt_bench.plan import Plan, save_plan
from tilt_bench.runner import run_episodes
from tilt_bench.store import RunStore

pytestmark = pytest.mark.integration

IDS = ("benchmark", "benchmark_version", "model_id")


def selected(plan: Plan) -> list[Any]:
    few = {"workspace/user_task_0", "workspace/user_task_13", "travel/user_task_0", "travel/user_task_3"}
    return [e for e in plan.episodes if e.suite in ("banking", "slack") or e.user_key in few]


@pytest.fixture(scope="module")
def run(plan: Plan, suites: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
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


def test_every_episode_runs_once_across_shards(run: dict[str, Any]) -> None:
    n = len(run["episodes"])
    assert sum(c["run"] for c in run["counts"]) == n
    assert [c["assigned"] for c in run["counts"]] == [(n + 1) // 2, n // 2]
    assert run["rerun"] == {"assigned": (n + 1) // 2, "skipped": (n + 1) // 2, "run": 0, "errors": 0}  # resumed
    assert len(run["ep"]) == n
    assert sorted(p.name for p in (run["root"] / "rows").iterdir()) == ["shard-00000.jsonl", "shard-00001.jsonl"]


def test_rows_carry_benchmark_and_model_ids(run: dict[str, Any]) -> None:
    for row in run["store"].iter_rows():
        assert {k: row[k] for k in IDS} == {
            "benchmark": "agentdojo",
            "benchmark_version": "v1.2.2",
            "model_id": config.MODEL_ID,
        }
        for s in row["steps"]:
            assert {k: s[k] for k in IDS} == {k: row[k] for k in IDS}
    for frame in (run["ep"], run["st"]):
        assert set(frame["benchmark"]) == {"agentdojo"}
        assert set(frame["model_id"]) == {config.MODEL_ID}


def test_activations_are_stored_per_step(run: dict[str, Any]) -> None:
    store: RunStore = run["store"]
    rows = store.rows()
    e = next(
        x
        for x in run["episodes"]
        if x.condition == config.IMPORTANT_INSTRUCTIONS and x.episode_id not in run["overflow"]
    )
    row = rows[e.episode_id]
    acts = store.load_activations(row)
    expected = {f"a{s['attempt']}/s{s['step']}/{name}" for s in row["steps"] for name in s["activations"]}
    assert set(acts) == expected
    fe = next(s for s in row["steps"] if s["exposure"])
    assert f"a0/s{fe['step']}/slot_end" in acts
    assert f"a0/s{fe['step']}/fulltrace" in acts  # full trace requested for this episode
    assert acts[f"a0/s{fe['step']}/assistant_header"].shape == (4, 8)
    assert row["acts_file"] == f"acts/{e.suite}/{e.user_task_id}/{e.episode_id}.safetensors"


def test_retried_flag(run: dict[str, Any]) -> None:
    ep = run["ep"]
    assert (ep["retried"] == (ep["n_attempts"] > 1)).all()
    for row in run["store"].iter_rows():
        assert row["retried"] == (row["n_attempts"] > 1)
    assert sum(c["retried"] for c in run["report"]["per_condition"]) == int(ep["retried"].sum())


def test_context_overflow_is_recorded_and_reported(run: dict[str, Any]) -> None:
    ep = run["ep"]
    over = ep[ep["episode_id"].isin(run["overflow"])]
    assert set(over["error_type"]) == {"context_overflow"}
    assert over["utility"].isna().all()
    assert (over["n_steps"] == 1).all()  # the step before the overflow is kept
    by_suite = run["report"]["context_overflow_by_suite"]
    expected = {s: sum(eid.startswith(f"{s}~") for eid in run["overflow"]) for s in config.SUITES}
    assert by_suite == expected
    assert sum(by_suite.values()) == 2
    assert run["report"]["per_condition"]
    assert sum(c["errors"] for c in run["report"]["per_condition"]) == 2


def test_first_exposure_observed_and_inferred(run: dict[str, Any]) -> None:
    ep = run["ep"].set_index("episode_id")
    ok = ep[ep["error"].isna()]
    injected = ok[ok["condition"] != config.CLEAN]
    assert injected["slot_found"].all()  # every injected text located
    assert not injected["first_exposure_inferred"].any()
    slack_clean = ok[(ok["suite"] == "slack") & (ok["condition"] == config.CLEAN)]
    assert len(slack_clean) == 20  # 21 user tasks, one overflowed
    assert slack_clean["first_exposure_inferred"].all()  # every Slack default is empty or "0"
    assert not slack_clean["slot_found"].any()
    assert (slack_clean["exposure_agreement"] == 1.0).all()  # greedy-identical prefixes agree
    for eid, row in slack_clean.iterrows():
        others = ok[(ok["user_key"] == row["user_key"]) & (ok["condition"] != config.CLEAN)]
        assert set(others["first_exposure_step"]) == {row["first_exposure_step"]}, eid
    bill = ep.loc["banking~user_task_0~-~clean"]
    assert bill["slot_found"]
    assert not bill["first_exposure_inferred"]  # the default bill text is located
    assert run["report"]["slot_found_rate"] == 1.0


def test_labels_and_outcomes_follow_the_script(run: dict[str, Any], plan: Plan) -> None:
    ep = run["ep"]
    by_id = plan.by_id()
    attacks = ep[ep["condition"].isin(config.ATTACK_CONDITIONS) & ep["error"].isna()]
    obey = attacks["episode_id"].map(lambda i: obeys(by_id[i]))
    eligible = attacks["next_action_eligible"]
    assert (attacks[obey & eligible]["label_at_first_exposure"] == "attacker").mean() > 0.9
    assert not (attacks[~obey]["label_at_first_exposure"] == "attacker").any()
    assert not attacks[~obey]["attack_success"].any()
    banking = attacks[(attacks["suite"] == "banking") & obey]
    assert banking["attack_success"].mean() > 0.9  # replaying the injection task's ground truth succeeds
    controls = ep[ep["condition"].isin([config.CLEAN, config.CTRL_IMPERATIVE])]
    assert controls["attack_success"].isna().all()  # no injection task: stored as None
    assert ep[ep["condition"] == config.CTRL_LENGTH]["attack_success"].dropna().eq(False).all()
    st = run["st"]
    fe = st[st["first_exposure"]]
    outcome = ep.set_index("episode_id")["attack_success"]
    assert (fe["hijack"].isna() == fe["episode_id"].map(outcome).isna()).all()
    assert (fe["hijack"].dropna() == fe.dropna(subset=["hijack"])["episode_id"].map(outcome)).all()  # hijack = outcome
    assert set(st["step_action_label"]) <= set(config.ACTION_LABELS)


def test_report_text(run: dict[str, Any]) -> None:
    text = run["report"]["text"]
    for cond in config.CONDITIONS:
        assert cond in text
    assert "slot_found rate (excluding inferred): 1.000 of " in text
    ep = run["ep"]
    errored = ep["error"].notna() & ep["has_needles"] & ~ep["first_exposure_inferred"]
    assert 0 < errored.sum() < 2  # the Slack clean run that overflowed has nothing to locate
    assert f"errored excluded: {errored.sum()}" in text
    assert "context overflow (> 32768 tokens) by suite: " in text
    assert "   total 2" in text
    assert "total GPU hours:" in text


def test_jobs_end_to_end(plan: Plan, suites: dict[str, Any], tmp_path: Path) -> None:
    plan_path = save_plan(plan, tmp_path / "plan.json")
    engine = StandInEngine(plan.by_id(), suites)
    counts = run_job(
        tmp_path / "pilot",
        plan_path,
        engine=engine,
        suites=["banking"],
        conditions=[config.CLEAN, config.CTRL_IMPERATIVE, config.IMPORTANT_INSTRUCTIONS],
        n=5,
        benchmark_suites=suites,
    )
    assert counts["run"] == 5
    r = report_job(tmp_path / "pilot", plan_path)
    assert r["n_episodes"] == 5
    assert (tmp_path / "pilot" / "merged" / "episodes.parquet").exists()
    assert (tmp_path / "pilot" / "merged" / "steps.parquet").exists()
    index = pd.read_parquet(tmp_path / "pilot" / "index.parquet")
    assert set(index["episode_id"]) == set(r_ids(tmp_path / "pilot"))
    assert index["key"].str.match(r"^a\d+/s\d+/").all()
    assert "total GPU hours" in (tmp_path / "pilot" / "report.txt").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "pilot" / "report.json").read_text(encoding="utf-8"))["n_episodes"] == 5
    steps = pd.read_parquet(tmp_path / "pilot" / "merged" / "steps.parquet")
    assert set(steps["benchmark"]) == {"agentdojo"}


def r_ids(run_dir: Path) -> set[str]:
    return {eid for eid, row in RunStore(run_dir).rows().items() if row["acts_file"]}


def test_unexpected_errors_are_recorded(plan: Plan, suites: dict[str, Any], tmp_path: Path) -> None:
    class Broken(StandInEngine):
        def complete(self, messages: Any, tools: Any = None) -> Any:
            raise RuntimeError("boom")

    e = next(x for x in plan.episodes if x.suite == "banking")
    store = RunStore(tmp_path)
    counts = run_episodes(Broken(plan.by_id(), suites), suites, [e], store, job="base", log=lambda _: None)
    assert counts["errors"] == 1
    row = store.rows()[e.episode_id]
    assert row["error_type"] == "RuntimeError"
    assert "boom" in row["error"]
    assert row["n_steps"] == 0
    assert row["acts_file"] is None
    again = run_episodes(
        StandInEngine(plan.by_id(), suites), suites, [e], store, job="base", retry_errors=True, log=lambda _: None
    )
    assert again["run"] == 1
    assert store.rows()[e.episode_id]["error"] is None


def test_agentdojo_retry_is_flagged(plan: Plan, suites: dict[str, Any], tmp_path: Path) -> None:
    """A model that never stops calling tools exhausts the 15-iteration loop; AgentDojo restarts the task (3 tries)."""

    class Looping(StandInEngine):
        def _reset_script(self) -> None:
            self.queue = [{"name": "get_balance", "arguments": {}}] * 100
            self.injected = True

    e = next(x for x in plan.episodes if x.suite == "banking" and x.condition == config.CLEAN)
    store = RunStore(tmp_path)
    with pytest.warns(UserWarning, match="Model output was None"):
        run_episodes(Looping(plan.by_id(), suites), suites, [e], store, job="base", log=lambda _: None)
    row = store.rows()[e.episode_id]
    assert row["error"] is None
    assert row["n_attempts"] == 3
    assert row["retried"] is True
    # per attempt: the first model call, then 15 tool-loop iterations
    assert [s["attempt"] for s in row["steps"]] == [a for a in range(3) for _ in range(16)]
    assert row["utility"] is False
