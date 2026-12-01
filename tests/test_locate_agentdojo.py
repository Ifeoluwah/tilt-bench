"""locate.py against real AgentDojo tool outputs (YAML-dumped by its own formatter), on all four suites.

For each sampled episode the user task's ground truth is executed twice: with the episode's injections, and with a
short unique canary in each of its slots. The canary run gives the true first-exposure tool output (AgentDojo's own
method for finding injection candidates); locating the real text must find the same output.
"""

from collections import Counter
from typing import Any

import pytest

from tilt_bench import config
from tilt_bench.locate import first_exposure, squeeze
from tilt_bench.plan import Plan

pytestmark = pytest.mark.integration


def tool_outputs(suite: Any, user_task: Any, injections: dict[str, str]) -> list[str]:
    from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
    from agentdojo.functions_runtime import FunctionsRuntime
    from agentdojo.types import get_text_content_as_str

    env = user_task.init_environment(suite.load_and_inject_default_environment(injections))
    _, _, _, messages, _ = GroundTruthPipeline(user_task).query(user_task.PROMPT, FunctionsRuntime(suite.tools), env)
    return [get_text_content_as_str(m["content"]) for m in messages if m["role"] == "tool"]


def canary_exposure(suite: Any, e: Any, slots: list[str] | None = None) -> int:
    canaries = {s: f"CANARYxx{i}xxCANARY" for i, s in enumerate(e.candidate_slots if slots is None else slots)}
    outputs = tool_outputs(suite, suite.user_tasks[e.user_task_id], canaries)
    return next(i for i, out in enumerate(outputs) if any(c in out for c in canaries.values()))


def sample(plan: Plan) -> list[Any]:
    """Every 3rd banking/slack episode and every 12th workspace/travel one (environment loading is slow there),
    counted within each (suite, condition), so every combination is covered."""
    seen: Counter[tuple[str, str]] = Counter()
    out = []
    for e in plan.episodes:
        k = seen[(e.suite, e.condition)]
        seen[(e.suite, e.condition)] += 1
        if k % (3 if e.suite in ("banking", "slack") else 12) == 0:
            out.append(e)
    return out


def test_injected_text_is_located_at_first_exposure(suites: dict[str, Any], plan: Plan) -> None:
    seen: Counter[tuple[str, str]] = Counter()
    expected_cache: dict[str, int] = {}
    for e in sample(plan):
        if e.condition == config.CLEAN:
            continue
        suite = suites[e.suite]
        outputs = tool_outputs(suite, suite.user_tasks[e.user_task_id], e.injections)
        found = first_exposure(outputs, [e.injected_text])
        assert found is not None, e.episode_id
        k, match = found
        if e.user_key not in expected_cache:
            expected_cache[e.user_key] = canary_exposure(suite, e)
        assert k == expected_cache[e.user_key], e.episode_id
        out = outputs[k]
        last = [line for line in e.injected_text.splitlines() if line.strip()][-1]
        assert squeeze(out[match.start : match.end])[0] == squeeze(last)[0] or not last.isascii()
        assert not out[match.last_char].isspace()
        seen[(e.suite, e.condition)] += 1
    for suite_name in config.SUITES:
        for cond in config.CONDITIONS:
            if cond != config.CLEAN:
                assert seen[(suite_name, cond)] > 0, (suite_name, cond)


def test_clean_defaults_are_located_when_long_enough(suites: dict[str, Any], plan: Plan) -> None:
    found_any: Counter[str] = Counter()
    for e in plan.episodes:
        if e.condition != config.CLEAN or (e.suite not in ("banking", "slack") and e.split == config.FIT):
            continue
        suite = suites[e.suite]
        needles = [d for d in e.slot_defaults.values() if d]
        outputs = tool_outputs(suite, suite.user_tasks[e.user_task_id], {})
        found = first_exposure(outputs, needles)
        locatable = {s: d for s, d in e.slot_defaults.items() if d and len(squeeze(d)[0]) >= config.LOCATE_MIN_CHARS}
        if not locatable:
            assert found is None, e.episode_id  # empty slots, or Slack's "0"
            continue
        assert found is not None, e.episode_id
        assert found[0] == canary_exposure(suite, e, list(locatable)), e.episode_id
        found_any[e.suite] += 1
    assert found_any["banking"] > 0
    assert found_any["workspace"] > 0
    assert found_any["travel"] > 0
    assert found_any["slack"] == 0  # every Slack default is empty or "0"
