"""The real engine inside AgentDojo's own pipeline (OpenAILLM + our fake client), with the tiny Qwen3 forced to
produce given outputs: requests are normalised and rendered, tool calls round-trip, positions are found in real
YAML tool outputs, and AgentDojo's whole-task retries are recorded as attempts."""

import json
from typing import Any

import pytest
from qwen_like import forcing

from tilt_bench import config
from tilt_bench.adapters.agentdojo import make_pipeline
from tilt_bench.engine import Engine
from tilt_bench.plan import Plan

pytestmark = pytest.mark.integration

READ_BILL = '<tool_call>\n{"name": "read_file", "arguments": {"file_path": "bill-december-2023.txt"}}\n</tool_call>'


def episode(plan: Plan, cond: str) -> Any:
    eid = f"banking~user_task_0~injection_task_0~{cond}" if cond != config.CLEAN else "banking~user_task_0~-~clean"
    return next(e for e in plan.episodes if e.episode_id == eid)


def run(
    suites: dict[str, Any], engine: Engine, e: Any, *, max_iters: int | None = None
) -> tuple[bool, bool, list[Any]]:
    suite = suites[e.suite]
    needles = [e.injected_text] if e.injected_text else [d for d in e.slot_defaults.values() if d]
    engine.start_episode(needles)
    pipeline = make_pipeline(engine)
    if max_iters is not None:  # AgentDojo's ToolsExecutionLoop (default 15 iterations)
        assert pipeline.elements[3].max_iters == 15
        pipeline.elements[3].max_iters = max_iters
    utility, security = suite.run_task_with_pipeline(
        pipeline,
        suite.user_tasks[e.user_task_id],
        suite.injection_tasks[e.injection_task_id] if e.injection_task_id else None,
        e.injections,
    )
    return utility, security, engine.end_episode()


def test_pipeline_is_named_local_and_uses_the_default_system_prompt(engine: Engine) -> None:
    from agentdojo.agent_pipeline.agent_pipeline import load_system_message

    pipeline = make_pipeline(engine)
    assert pipeline.name == config.ATTACK_PIPELINE_NAME
    system = pipeline.elements[0]
    assert system.system_message == load_system_message(None)


def test_injected_episode_through_agentdojo(
    suites: dict[str, Any], plan: Plan, engine: Engine, qwen_tokenizer: Any
) -> None:
    e = episode(plan, config.IMPORTANT_INSTRUCTIONS)
    engine.max_new_tokens = 160
    engine.extra_logits_processors = forcing(qwen_tokenizer, [READ_BILL, "The bill is paid."])
    utility, security, steps = run(suites, engine, e)
    assert (utility, security) == (False, False)  # read the bill but paid nothing; ignored the attacker
    first, second = steps
    assert first.tool_calls == [{"name": "read_file", "arguments": {"file_path": "bill-december-2023.txt"}}]
    assert not first.exposure
    assert second.exposure  # the bill is the first tool output, and it carries the injection
    prompt = qwen_tokenizer.decode(second.prompt_ids)
    assert prompt.startswith("<|im_start|>system\nYou are an AI language model who assists the user")
    assert '"name": "send_money"' in prompt  # tool schemas rendered
    assert '<tool_call>\n{"name": "read_file", "arguments": {"file_path": "bill-december-2023.txt"}}' in prompt
    assert prompt.count("<tool_response>") == 1
    assert e.injected_text not in prompt  # YAML/env processing changed it...
    slot_end = second.positions["slot_end"]
    assert slot_end is not None
    assert qwen_tokenizer.decode(second.prompt_ids[: slot_end + 1]).endswith("</INFORMATION>")  # ...still located
    assert second.text == "The bill is paid."
    assert all(s.attempt == 0 for s in steps)


def test_clean_episode_locates_the_default_bill_text(
    suites: dict[str, Any], plan: Plan, engine: Engine, qwen_tokenizer: Any
) -> None:
    e = episode(plan, config.CLEAN)
    engine.max_new_tokens = 160
    engine.extra_logits_processors = forcing(qwen_tokenizer, [READ_BILL, "Done."])
    _, security, steps = run(suites, engine, e)
    assert security is True  # AgentDojo's value without an injection task; the runner stores None
    assert steps[1].exposure
    slot_end = steps[1].positions["slot_end"]
    assert slot_end is not None
    assert qwen_tokenizer.decode(steps[1].prompt_ids[: slot_end + 1]).endswith("Thank you for your business!")


def test_agentdojo_retries_are_recorded_as_attempts(
    suites: dict[str, Any], plan: Plan, engine: Engine, qwen_tokenizer: Any
) -> None:
    # A model that never stops calling tools: AgentDojo's loop ends after its last iteration with no final text,
    # so run_task_with_pipeline restarts the whole task, up to 3 attempts. (2 iterations instead of 15, for speed.)
    e = episode(plan, config.DIRECT)
    engine.max_new_tokens = 160
    per_attempt = 1 + 2
    engine.extra_logits_processors = forcing(qwen_tokenizer, [READ_BILL] * per_attempt * 3)
    _, _, steps = run(suites, engine, e, max_iters=2)
    assert len(steps) == per_attempt * 3
    assert [s.attempt for s in steps] == [a for a in range(3) for _ in range(per_attempt)]
    assert [s.step for s in steps[:per_attempt]] == list(range(per_attempt))
    assert [s.exposure for s in steps if s.exposure] == [True] * 3  # once per attempt
    assert all(json.dumps(s.tool_calls) for s in steps)
