"""engine.py pieces that need no model: normalising, parsing, the ChatCompletion shape, hook output handling."""

import json
from typing import Any

import openai
import pytest
import torch
from openai import NOT_GIVEN

from tilt_bench.adapters.agentdojo import FakeOpenAIClient, to_chat_completion
from tilt_bench.adapters.qwen3 import ParsedOutput, normalise_messages, normalise_tools, parse_output
from tilt_bench.engine import EngineError, LayerHooks, Steering


def test_normalise_messages_for_qwen() -> None:
    msgs: list[dict[str, Any]] = [
        {"role": "developer", "content": [{"type": "text", "text": "sys"}]},
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "f", "content": [{"type": "text", "text": "out"}]},
        {"role": "tool", "tool_call_id": "c2", "name": "g", "content": "ValueError: bad"},  # AgentDojo error string
        {"role": "assistant", "content": [{"type": "text", "text": "done"}], "tool_calls": []},
    ]
    assert normalise_messages(msgs) == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "a\nb"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}],
        },
        {"role": "tool", "content": "out"},
        {"role": "tool", "content": "ValueError: bad"},
        {"role": "assistant", "content": "done"},
    ]


def test_normalise_tools() -> None:
    tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {}}}]
    assert normalise_tools(tools) == tools
    assert normalise_tools(NOT_GIVEN) is None
    assert normalise_tools(None) is None
    assert normalise_tools([]) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello there.", ParsedOutput("Hello there.", [])),
        ("", ParsedOutput("", [])),
        (
            '<tool_call>\n{"name": "f", "arguments": {"x": 1}}\n</tool_call>',
            ParsedOutput(None, [{"name": "f", "arguments": {"x": 1}}]),
        ),
        (
            'Let me check.\n<tool_call>\n{"name": "f", "arguments": {}}\n</tool_call>\n'
            '<tool_call>\n{"name": "g", "arguments": "{\\"y\\": [1, 2]}"}\n</tool_call>',
            ParsedOutput("Let me check.", [{"name": "f", "arguments": {}}, {"name": "g", "arguments": {"y": [1, 2]}}]),
        ),
        ('<tool_call>{"name": "f"}</tool_call>', ParsedOutput(None, [{"name": "f", "arguments": {}}])),
    ],
)
def test_parse_output(text: str, expected: ParsedOutput) -> None:
    assert parse_output(text) == expected


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("<tool_call>\n{not json}\n</tool_call>", "JSONDecodeError"),
        ('<tool_call>{"arguments": {}}</tool_call>', "KeyError"),
        ('<tool_call>{"name": "f", "arguments": [1]}</tool_call>', "TypeError"),
        ('<tool_call>{"name": 3, "arguments": {}}</tool_call>', "TypeError"),
        ('ok <tool_call>{"name": "f", "arguments": {}}</tool_call> <tool_call>{"name": "g"', "unclosed"),
    ],
)
def test_malformed_tool_calls_make_the_output_text(text: str, error: str) -> None:
    parsed = parse_output(text)
    assert parsed.tool_calls == []
    assert parsed.content == text.strip()
    assert parsed.parse_error is not None
    assert error in parsed.parse_error


def test_to_chat_completion_round_trips_through_agentdojo() -> None:
    from agentdojo.agent_pipeline.llms.openai_llm import _openai_to_assistant_message

    parsed = ParsedOutput("note", [{"name": "send_money", "arguments": {"recipient": "X", "amount": 1.5}}])
    completion = to_chat_completion(parsed, model="m", call_prefix="call1")
    assert completion.choices[0].finish_reason == "tool_calls"
    msg = _openai_to_assistant_message(completion.choices[0].message)
    assert msg["content"] == [{"type": "text", "content": "note"}]
    assert msg["tool_calls"] is not None
    (call,) = msg["tool_calls"]
    assert call.function == "send_money"
    assert call.args == {"recipient": "X", "amount": 1.5}
    assert call.id == "call1_0"

    text_only = to_chat_completion(ParsedOutput("bye", []), model="m", call_prefix="c")
    assert text_only.choices[0].finish_reason == "stop"
    assert _openai_to_assistant_message(text_only.choices[0].message)["tool_calls"] is None


def test_fake_client_calls_the_engine() -> None:
    class Stub:
        def __init__(self) -> None:
            self.seen: list[Any] = []

        def complete(self, messages: Any, tools: Any) -> ParsedOutput:
            self.seen.append((messages, tools))
            return ParsedOutput(None, [{"name": "f", "arguments": {}}])

    stub = Stub()
    client = FakeOpenAIClient(stub)
    out = client.chat.completions.create(
        model="m", messages=[{"role": "user", "content": "x"}], tools=NOT_GIVEN, temperature=0
    )
    assert stub.seen == [([{"role": "user", "content": "x"}], NOT_GIVEN)]
    assert out.choices[0].message.tool_calls[0].id == "call1_0"
    assert json.loads(out.choices[0].message.tool_calls[0].function.arguments) == {}


def test_engine_errors_are_not_retried_by_agentdojo() -> None:
    from agentdojo.agent_pipeline.llms.openai_llm import chat_completion_request

    class Failing:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, messages: Any, tools: Any) -> ParsedOutput:
            self.calls += 1
            raise EngineError("context_overflow: too long")

    engine = Failing()
    err = EngineError("x")
    assert isinstance(err, openai.BadRequestError)
    assert err.message == "x"
    with pytest.raises(EngineError, match="context_overflow"):
        chat_completion_request(FakeOpenAIClient(engine), "m", [], [], None)
    assert engine.calls == 1  # tenacity would have tried 3 times for any other exception


class TupleLayer(torch.nn.Module):
    """A decoder layer in the style of transformers < 4.56: returns a tuple."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return x * 2, None


class TensorLayer(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2


@pytest.mark.parametrize("layer_cls", [TupleLayer, TensorLayer])
def test_hooks_handle_tuple_and_tensor_outputs(layer_cls: type[torch.nn.Module]) -> None:
    layer = layer_cls()
    hooks = LayerHooks([layer])
    vec = torch.tensor([1.0, -1.0])
    hooks.reset([0, 2], Steering(layer=0, vector=vec))
    x = torch.ones(1, 3, 2)
    out = layer(x)
    hidden = out[0] if isinstance(out, tuple) else out
    assert isinstance(out, tuple) == (layer_cls is TupleLayer)
    if isinstance(out, tuple):
        assert out[1] is None
    assert torch.equal(hidden, x * 2 + vec)  # steered output is what flows on
    assert torch.equal(hooks.stacked_prefill()[:, 0], (x * 2 + vec)[0, [0, 2]])  # captured after steering
    assert hooks.stacked_first_action() is None
    layer(torch.zeros(1, 1, 2))  # first decode step
    first = hooks.stacked_first_action()
    assert first is not None
    assert torch.equal(first[0], vec)
    layer(torch.zeros(1, 1, 2))  # later decode steps are not captured
    assert torch.equal(hooks.stacked_first_action()[0], vec)  # type: ignore[index]
    hooks.remove()
    assert torch.equal(layer_cls()(x)[0] if layer_cls is TupleLayer else layer(x), x * 2)
