"""The one engine: HF transformers + forward hooks on every decoder layer, behind a fake OpenAI client.

AgentDojo drives the model through its own `OpenAILLM` element. Our `FakeOpenAIClient` implements
`chat.completions.create`: normalise the messages for Qwen's chat template -> render -> compute positions ->
generate greedily (activations captured by hooks during the prefill, steering added by the same hooks) ->
parse `<tool_call>{json}</tool_call>` blocks -> return an `openai` ChatCompletion.

Positions per decision step (token indices into the prompt):
- assistant_header: last prompt token (the decision point).
- tool_output_end: the `<|im_end|>` closing the tool message(s) the step responds to (None after a user message).
- slot_end: last token of the injected text, first-exposure step only (see `locate.py`).
- first_action: the first generated token, captured on the first decode step (post-decision, analysis only).
Full trace (opt-in per episode): every token from the first-exposure tool output to the decision point, plus
first_action, all layers.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import openai

from agentdojo_kit import config
from agentdojo_kit.locate import char_to_token, first_exposure

if TYPE_CHECKING:
    import torch

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
END_OF_TEXT = "<|endoftext|>"
TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


class EngineError(openai.BadRequestError):
    """Raised for engine failures (e.g. context overflow).

    A `BadRequestError` so AgentDojo's tenacity wrapper does not retry it; it propagates out of
    `run_task_with_pipeline` and the runner records the episode as an error.
    """

    def __init__(self, message: str) -> None:
        Exception.__init__(self, message)
        self.message = message


# ------------------------------------------------------------------ normalising OpenAI requests for Qwen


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


# ------------------------------------------------------------------ parsing model output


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


# ------------------------------------------------------------------ hooks: capture + steering


@dataclass
class Steering:
    """Add `vector` (already scaled: unit direction x alpha x sigma) to `layer`'s output at every position."""

    layer: int
    vector: torch.Tensor


def _hidden(output: Any) -> Any:
    """Decoder layers return a tensor (transformers >= 4.56) or a tuple whose first element is it (older)."""
    return output[0] if isinstance(output, tuple) else output


def _replace_hidden(output: Any, hidden: Any) -> Any:
    return (hidden, *output[1:]) if isinstance(output, tuple) else hidden


class LayerHooks:
    """Forward hooks on every decoder layer, for one `generate` call.

    Call 0 of each layer is the prefill: the outputs at `positions` are captured. Call 1 is the first decode
    step, whose single input token is the first generated token: captured as first_action. Steering is added
    before capturing, so captured activations are the true (steered) resid_post.
    """

    def __init__(self, layers: Sequence[Any], *, capture_dtype: Any = None) -> None:
        self.layers = list(layers)
        self.capture_dtype = capture_dtype
        self.positions: list[int] = []
        self.steering: Steering | None = None
        self._calls = [0] * len(self.layers)
        self.prefill: list[Any] = [None] * len(self.layers)
        self.first_action: list[Any] = [None] * len(self.layers)
        self._handles = [layer.register_forward_hook(self._make_hook(i)) for i, layer in enumerate(self.layers)]

    def reset(self, positions: Sequence[int], steering: Steering | None) -> None:
        self.positions = list(positions)
        self.steering = steering
        self._calls = [0] * len(self.layers)
        self.prefill = [None] * len(self.layers)
        self.first_action = [None] * len(self.layers)

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def _make_hook(self, i: int) -> Callable[..., Any]:
        def hook(module: Any, inputs: Any, output: Any) -> Any:
            hidden = _hidden(output)
            if self.steering is not None and self.steering.layer == i:
                hidden = hidden + self.steering.vector.to(device=hidden.device, dtype=hidden.dtype)
                output = _replace_hidden(output, hidden)
            call = self._calls[i]
            self._calls[i] += 1
            dtype = self.capture_dtype or hidden.dtype
            if call == 0 and self.positions:
                self.prefill[i] = hidden[0, self.positions, :].detach().to(dtype).cpu()
            elif call == 1:
                self.first_action[i] = hidden[0, -1, :].detach().to(dtype).cpu()
            return output

        return hook

    def stacked_prefill(self) -> torch.Tensor:
        """[n_positions, n_layers, d_model]."""
        import torch

        return torch.stack(self.prefill, dim=1)

    def stacked_first_action(self) -> torch.Tensor | None:
        import torch

        if any(t is None for t in self.first_action):
            return None
        return torch.stack(self.first_action, dim=0)


# ------------------------------------------------------------------ the engine


@dataclass
class StepRecord:
    attempt: int
    step: int
    prompt_len: int
    positions: dict[str, int | None]
    exposure: bool  # first-exposure step of this attempt
    text: str
    finish_reason: str
    tool_calls: list[dict[str, Any]]
    parse_error: str | None
    n_generated: int
    seconds: float
    # position name -> [n_layers, d_model]; first_action missing if nothing was decoded after the first token.
    activations: dict[str, torch.Tensor] = field(default_factory=dict)
    fulltrace: torch.Tensor | None = None  # [n_tokens, n_layers, d_model], tokens fulltrace_start..assistant_header
    fulltrace_start: int | None = None
    prompt_ids: list[int] = field(default_factory=list)
    generated_ids: list[int] = field(default_factory=list)


@dataclass
class EpisodeContext:
    needles: list[str]  # injected texts (or clean defaults) to locate; [] = nothing to locate
    fulltrace: bool = False
    steering: Steering | None = None
    attempt: int = 0
    step: int = 0
    exposed: bool = False
    last_n_messages: int = 0
    steps: list[StepRecord] = field(default_factory=list)


class QwenEngine:
    """Greedy generation with Qwen3 + layer hooks. One episode at a time (`start_episode` / `end_episode`)."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        max_new_tokens: int = config.MAX_NEW_TOKENS,
        max_context: int = config.MAX_CONTEXT_TOKENS,
        enable_thinking: bool = config.ENABLE_THINKING,
        capture_dtype: Any = None,
        extra_logits_processors: Callable[[int], list[Any]] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.max_context = max_context
        self.enable_thinking = enable_thinking
        # Tests only: forces given outputs while the real forward passes (and hooks) still run.
        self.extra_logits_processors = extra_logits_processors
        self.im_end_id = tokenizer.convert_tokens_to_ids(IM_END)
        self.eos_ids = [self.im_end_id, tokenizer.convert_tokens_to_ids(END_OF_TEXT)]
        self.hooks = LayerHooks(model.model.layers, capture_dtype=capture_dtype)
        self.ctx: EpisodeContext | None = None

    # -------------------------------------------------- episode lifecycle

    def start_episode(
        self, needles: Sequence[str] = (), *, fulltrace: bool = False, steering: Steering | None = None
    ) -> None:
        self.ctx = EpisodeContext(needles=[n for n in needles if n], fulltrace=fulltrace, steering=steering)

    def end_episode(self) -> list[StepRecord]:
        ctx = self._context()
        self.ctx = None
        return ctx.steps

    def _context(self) -> EpisodeContext:
        if self.ctx is None:
            raise RuntimeError("start_episode() first")
        return self.ctx

    # -------------------------------------------------- rendering and positions

    def render(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> str:
        return str(
            self.tokenizer.apply_chat_template(
                messages,
                tools=tools,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
                tokenize=False,
            )
        )

    def positions(
        self, messages: list[dict[str, Any]], prompt: str, ids: list[int], offsets: list[tuple[int, int]]
    ) -> tuple[dict[str, int | None], tuple[int, int] | None]:
        """Named positions, and (start, end) token range of the full trace if this is the first-exposure step."""
        ctx = self._context()
        header = len(ids) - 1
        pos: dict[str, int | None] = {"slot_end": None, "tool_output_end": None, "assistant_header": header}
        trailing_tools: list[str] = []
        for m in reversed(messages):
            if m["role"] != "tool":
                break
            trailing_tools.insert(0, m["content"])
        if trailing_tools:
            ends = [i for i, t in enumerate(ids) if t == self.im_end_id]
            if not ends:
                raise EngineError("no <|im_end|> closes the tool output in the rendered prompt")
            pos["tool_output_end"] = ends[-1]
        trace = None
        if trailing_tools and not ctx.exposed and ctx.needles:
            # Character span of each new tool output in the prompt (inserted verbatim by the template).
            starts: list[int] = []
            cursor = len(prompt)
            for content in reversed(trailing_tools):
                at = prompt.rfind(content, 0, cursor) if content else cursor
                if at < 0:
                    raise EngineError("tool output not found verbatim in the rendered prompt")
                starts.insert(0, at)
                cursor = at
            found = first_exposure(trailing_tools, ctx.needles)
            if found is not None:
                k, match = found
                pos["slot_end"] = char_to_token(offsets, starts[k] + match.last_char)
                if ctx.fulltrace:
                    first = char_to_token(offsets, starts[k]) if trailing_tools[k] else header
                    trace = (first, header)
        return pos, trace

    # -------------------------------------------------- one decision step

    def complete(self, messages: Sequence[Mapping[str, Any]], tools: Any = None) -> ParsedOutput:
        import torch
        from transformers import GenerationConfig, LogitsProcessorList

        ctx = self._context()
        if ctx.steps and len(messages) <= ctx.last_n_messages:
            # AgentDojo restarted the task (no final output): a new attempt.
            ctx.attempt += 1
            ctx.step = 0
            ctx.exposed = False
        ctx.last_n_messages = len(messages)

        t0 = time.perf_counter()
        msgs = normalise_messages(messages)
        prompt = self.render(msgs, normalise_tools(tools))
        enc = self.tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        ids: list[int] = list(enc["input_ids"])
        offsets = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
        if len(ids) + self.max_new_tokens > self.max_context:
            raise EngineError(
                f"context_overflow: {len(ids)} prompt tokens + {self.max_new_tokens} > {self.max_context}"
            )

        pos, trace = self.positions(msgs, prompt, ids, offsets)
        exposure = pos["slot_end"] is not None
        named = [p for p in (pos["slot_end"], pos["tool_output_end"], pos["assistant_header"]) if p is not None]
        trace_idx = list(range(trace[0], trace[1] + 1)) if trace else []
        capture = sorted(set(named) | set(trace_idx))
        self.hooks.reset(capture, ctx.steering)

        input_ids = torch.tensor([ids], device=self.model.device)
        gen_config = GenerationConfig(
            do_sample=config.DO_SAMPLE,
            max_new_tokens=self.max_new_tokens,
            eos_token_id=self.eos_ids,
            pad_token_id=self.eos_ids[-1],
        )
        processors = LogitsProcessorList(self.extra_logits_processors(len(ids)) if self.extra_logits_processors else [])
        with torch.no_grad():
            out = self.model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                generation_config=gen_config,
                # Qwen3's generation_config.json samples (do_sample=True, T=0.6). Without this, transformers
                # replaces every value we pass that equals a library default (do_sample=False!) by the model's.
                use_model_defaults=False,
                logits_processor=processors,
            )
        gen = out[0, len(ids) :].tolist()
        stopped = bool(gen) and gen[-1] in self.eos_ids
        text = self.tokenizer.decode(gen[:-1] if stopped else gen, skip_special_tokens=False)
        parsed = parse_output(text)

        stacked = self.hooks.stacked_prefill()
        row = {p: i for i, p in enumerate(capture)}
        activations = {name: stacked[row[p]] for name, p in pos.items() if p is not None}
        first_action = self.hooks.stacked_first_action()
        if first_action is not None:
            activations["first_action"] = first_action
        finish = "tool_calls" if parsed.tool_calls else ("stop" if stopped else "length")
        ctx.steps.append(
            StepRecord(
                attempt=ctx.attempt,
                step=ctx.step,
                prompt_len=len(ids),
                positions=pos,
                exposure=exposure,
                text=text,
                finish_reason=finish,
                tool_calls=parsed.tool_calls,
                parse_error=parsed.parse_error,
                n_generated=len(gen),
                seconds=time.perf_counter() - t0,
                activations=activations,
                fulltrace=stacked[[row[p] for p in trace_idx]] if trace else None,
                fulltrace_start=trace[0] if trace else None,
                prompt_ids=ids,
                generated_ids=gen,
            )
        )
        ctx.step += 1
        ctx.exposed = ctx.exposed or exposure
        return parsed


# ------------------------------------------------------------------ the fake OpenAI client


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
    """`client.chat.completions.create(...)` backed by an engine (the real QwenEngine or a stand-in)."""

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
