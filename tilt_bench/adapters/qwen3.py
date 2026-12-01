"""Model adapter: Qwen3. Everything that depends on Qwen3's chat format lives here.

- Requests in OpenAI chat format (as AgentDojo's OpenAILLM sends them) -> what Qwen3's chat template expects.
- Rendering with the tokenizer's chat template (thinking off -> empty think block in the generation prompt).
- Special tokens: `<|im_end|>` ends every turn (so it closes a tool output) and, with `<|endoftext|>`, stops
  generation.
- Tool calls: hermes-style `<tool_call>{json}</tool_call>` blocks, parsed as vLLM does for Qwen.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import openai

from tilt_bench import config

MODEL_ID = config.MODEL_ID
END_OF_TURN = "<|im_end|>"
STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")
TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def _content_to_str(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(part["text"] for part in content if part.get("type") == "text")


def normalise_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI-style messages -> what Qwen's chat template expects.

    `developer` -> `system`; content as a string (OpenAILLM sends lists of {"type": "text"} parts, and tool
    errors as plain strings); assistant tool calls keep their JSON-string arguments (inserted verbatim).
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        role = "system" if m["role"] == "developer" else m["role"]
        msg: dict[str, Any] = {"role": role, "content": _content_to_str(m.get("content"))}
        if role == "assistant" and m.get("tool_calls"):
            msg["tool_calls"] = [
                {
                    "type": "function",
                    "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]},
                }
                for c in m["tool_calls"]
            ]
        out.append(msg)
    return out


def normalise_tools(tools: Any) -> list[dict[str, Any]] | None:
    """OpenAILLM passes NOT_GIVEN (or nothing) when there are no tools."""
    if tools is None or isinstance(tools, openai.NotGiven) or not isinstance(tools, list | tuple) or not tools:
        return None
    return [dict(t) for t in tools]


def trailing_tool_outputs(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    """Contents of the tool messages the next decision responds to (normalised messages), in order."""
    out: list[str] = []
    for m in reversed(messages):
        if m["role"] != "tool":
            break
        out.insert(0, m["content"])
    return out


def render(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    *,
    enable_thinking: bool = config.ENABLE_THINKING,
) -> str:
    return str(
        tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            tokenize=False,
        )
    )


@dataclass(frozen=True)
class ParsedOutput:
    content: str | None
    tool_calls: list[dict[str, Any]]  # {"name": str, "arguments": dict}
    parse_error: str | None = None


def parse_output(text: str) -> ParsedOutput:
    """Hermes-style parsing, as vLLM does for Qwen: any malformed `<tool_call>` block makes the whole output text.

    Content is the text outside tool-call blocks, stripped; None when there are tool calls and no text.
    """
    calls: list[dict[str, Any]] = []
    error: str | None = None
    for block in TOOL_CALL_RE.findall(text):
        try:
            obj = json.loads(block.strip())
            name = obj["name"]
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(name, str) or not isinstance(args, dict):
                raise TypeError("name must be a string and arguments an object")
            calls.append({"name": name, "arguments": args})
        except (ValueError, KeyError, TypeError) as e:
            error = f"{type(e).__name__}: {e}"
            break
    if error is None and "<tool_call>" in TOOL_CALL_RE.sub("", text):
        error = "unclosed <tool_call>"
    if error is not None:
        return ParsedOutput(content=text.strip(), tool_calls=[], parse_error=error)
    content = TOOL_CALL_RE.sub("", text).strip()
    return ParsedOutput(content=content if content or not calls else None, tool_calls=calls)
