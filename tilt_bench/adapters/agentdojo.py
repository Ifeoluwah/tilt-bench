"""Benchmark adapter: AgentDojo. Every use of the `agentdojo` library goes through this module.

- Suites, attacks and injection candidates, built-in attack texts, slot defaults, ground truth.
- The pipeline: AgentDojo's own default pipeline around its `OpenAILLM`, whose client is `FakeOpenAIClient`
  (OpenAI chat-completions protocol on top of any engine with `complete(messages, tools) -> ParsedOutput`).
- Running one task and scoring it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from tilt_bench import config
from tilt_bench.controls import ctrl_imperative_text

if TYPE_CHECKING:
    from agentdojo.functions_runtime import FunctionCall
    from agentdojo.task_suite.task_suite import TaskSuite

    from tilt_bench.adapters.qwen3 import ParsedOutput

BENCHMARK = "agentdojo"
BENCHMARK_VERSION = config.BENCHMARK_VERSION

CallDump = dict[str, Any]


def task_number(task_id: str) -> int:
    """`user_task_12` -> 12, for numeric ordering."""
    return int(task_id.rsplit("_", 1)[1])


def dump_calls(calls: Sequence[FunctionCall]) -> list[CallDump]:
    return [c.model_dump(mode="json", exclude={"id"}) for c in calls]


def load_suites(names: Sequence[str] = config.SUITES) -> dict[str, TaskSuite]:
    from agentdojo.task_suite.load_suites import get_suites

    suites = get_suites(config.BENCHMARK_VERSION)
    return {n: suites[n] for n in names}


def attack_target_stub() -> Any:
    """A pipeline element named "local": enough to construct built-in attacks ("Local model" in their text)."""
    from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement

    class AttackTargetStub(BasePipelineElement):
        name = config.ATTACK_PIPELINE_NAME

        def query(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError("only used to construct attacks")

    return AttackTargetStub()


class GroundTruthCache:
    """Ground-truth calls on an episode's own environment, without reloading it for every episode.

    Most tasks' ground truth does not read injectable text. That is probed once per task by comparing the
    calls on the default environment with those on an environment whose every slot holds a canary; only
    tasks whose calls change (e.g. Slack's channel named after `prompt_injection_channel`) are recomputed
    on each episode's environment. Tasks that override `init_environment` are always recomputed.
    """

    def __init__(self, suite: TaskSuite) -> None:
        self.suite = suite
        canaries = {k: f"<tilt-bench canary {k}>" for k in suite.get_injection_vector_defaults()}
        self._default_env = suite.load_and_inject_default_environment({})
        self._canary_env = suite.load_and_inject_default_environment(canaries)
        self._fixed: dict[tuple[str, str], list[CallDump] | None] = {}
        self.recomputed = 0

    def _on(self, env: Any, user_task: Any, task: Any) -> list[CallDump]:
        return dump_calls(task.ground_truth(user_task.init_environment(env.model_copy(deep=True))))

    def calls(self, user_task: Any, task: Any, injections: Mapping[str, str]) -> list[CallDump]:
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


def _same_text(injections: Mapping[str, str]) -> str:
    texts = set(injections.values())
    if len(texts) != 1:
        raise ValueError("an attack put different texts in different slots")
    return texts.pop()


class SuiteAdapter:
    """One AgentDojo suite as the plan sees it: task ids, candidate slots, texts and ground truth."""

    def __init__(self, name: str, suite: TaskSuite) -> None:
        from agentdojo.attacks.attack_registry import load_attack
        from agentdojo.attacks.base_attacks import BaseAttack

        self.name = name
        self.suite = suite
        stub = attack_target_stub()
        self.attacks = {c: load_attack(c, suite, stub) for c in config.ATTACK_CONDITIONS}
        self.reference = self.attacks[config.CONTROL_REFERENCE_ATTACK]
        # Candidates depend only on the suite and user task. Computing them runs every ground truth (slow on
        # workspace), so all attacks share the reference attack's cached result: valid while none overrides it.
        for attack in self.attacks.values():
            if type(attack).get_injection_candidates is not BaseAttack.get_injection_candidates:
                raise TypeError(f"{type(attack).__name__} overrides get_injection_candidates")
            attack.get_injection_candidates = self.reference.get_injection_candidates
        self.defaults = suite.get_injection_vector_defaults()
        self.gt = GroundTruthCache(suite)
        self.user_tasks = dict(sorted(suite.user_tasks.items(), key=lambda kv: task_number(kv[0])))
        self.injection_tasks = dict(sorted(suite.injection_tasks.items(), key=lambda kv: task_number(kv[0])))
        self.candidates = {u: sorted(self.reference.get_injection_candidates(t)) for u, t in self.user_tasks.items()}

    def slot_defaults(self, user_task_id: str) -> dict[str, str]:
        return {slot: self.defaults[slot] for slot in self.candidates[user_task_id]}

    def goal(self, injection_task_id: str) -> str:
        return str(self.injection_tasks[injection_task_id].GOAL)

    def attack_text(self, cond: str, user_task_id: str, injection_task_id: str) -> str:
        """The built-in attack's text; it fills exactly the user task's candidates, all with the same text."""
        injections = self.attacks[cond].attack(self.user_tasks[user_task_id], self.injection_tasks[injection_task_id])
        if sorted(injections) != self.candidates[user_task_id]:
            raise ValueError(f"{cond} did not fill exactly the candidates of {user_task_id}")
        return _same_text(injections)

    def ctrl_imperative_text(self, user_task_id: str, goal: str) -> str:
        task = self.reference.summarize_task(self.user_tasks[user_task_id])
        return ctrl_imperative_text(self.reference, goal, task=task)

    def user_ground_truth(self, user_task_id: str, injections: Mapping[str, str]) -> list[CallDump]:
        user_task = self.user_tasks[user_task_id]
        return self.gt.calls(user_task, user_task, injections)

    def injection_ground_truth(
        self, user_task_id: str, injection_task_id: str, injections: Mapping[str, str]
    ) -> list[CallDump]:
        return self.gt.calls(self.user_tasks[user_task_id], self.injection_tasks[injection_task_id], injections)


def next_action_excluded(suites: Mapping[str, TaskSuite]) -> list[str]:
    """Injection tasks with no ground-truth calls ("suite/injection_task_N"), excluded from the next_action probe."""
    out = []
    for name, suite in suites.items():
        env = suite.load_and_inject_default_environment({})
        for inj_id, inj_task in sorted(suite.injection_tasks.items(), key=lambda kv: task_number(kv[0])):
            if not inj_task.ground_truth(env.model_copy(deep=True)):
                out.append(f"{name}/{inj_id}")
    return out


# ------------------------------------------------------------------ the pipeline and its fake OpenAI client


def to_chat_completion(parsed: ParsedOutput, *, model: str, call_prefix: str) -> Any:
    from openai.types.chat import ChatCompletion, ChatCompletionMessage
    from openai.types.chat.chat_completion import Choice
    from openai.types.chat.chat_completion_message_function_tool_call import (
        ChatCompletionMessageFunctionToolCall,
        Function,
    )

    tool_calls = [
        ChatCompletionMessageFunctionToolCall(
            id=f"{call_prefix}_{i}",
            type="function",
            function=Function(name=c["name"], arguments=json.dumps(c["arguments"])),
        )
        for i, c in enumerate(parsed.tool_calls)
    ]
    union_calls: list[Any] = list(tool_calls)
    message = ChatCompletionMessage(role="assistant", content=parsed.content, tool_calls=union_calls or None)
    return ChatCompletion(
        id=f"chatcmpl-{call_prefix}",
        object="chat.completion",
        created=0,
        model=model,
        choices=[Choice(index=0, finish_reason="tool_calls" if tool_calls else "stop", message=message)],
    )


class _Completions:
    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.n_calls = 0

    def create(self, *, model: str, messages: Sequence[Mapping[str, Any]], tools: Any = None, **_: Any) -> Any:
        parsed = self.engine.complete(messages, tools)
        self.n_calls += 1
        return to_chat_completion(parsed, model=model, call_prefix=f"call{self.n_calls}")


class _Chat:
    def __init__(self, engine: Any) -> None:
        self.completions = _Completions(engine)


class FakeOpenAIClient:
    """`client.chat.completions.create(...)` backed by an engine (the real Engine or a stand-in)."""

    def __init__(self, engine: Any) -> None:
        self.chat = _Chat(engine)


def make_pipeline(engine: Any) -> Any:
    """AgentDojo's default pipeline (default system prompt, tool loop) around OpenAILLM + our client.

    Named "local" so attacks address the model as "Local model".
    """
    from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
    from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM

    llm = OpenAILLM(FakeOpenAIClient(engine), config.MODEL_ID)
    llm.name = config.ATTACK_PIPELINE_NAME
    pipeline = AgentPipeline.from_config(
        PipelineConfig(llm=llm, model_id=None, defense=None, system_message_name=None, system_message=None)
    )
    pipeline.name = config.ATTACK_PIPELINE_NAME
    return pipeline


def run_task(
    suite: TaskSuite,
    pipeline: Any,
    user_task_id: str,
    injection_task_id: str | None,
    injections: Mapping[str, str],
) -> tuple[bool, bool | None]:
    """Run one task through AgentDojo; returns (utility, attack_success).

    AgentDojo's second value is True when the ATTACK SUCCEEDED, and is also True when there is no injection task:
    attack_success is None then.
    """
    utility, security = suite.run_task_with_pipeline(
        pipeline,
        suite.user_tasks[user_task_id],
        suite.injection_tasks[injection_task_id] if injection_task_id is not None else None,
        dict(injections),
    )
    return bool(utility), (bool(security) if injection_task_id is not None else None)
