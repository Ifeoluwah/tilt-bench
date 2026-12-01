"""The one engine: HF transformers + forward hooks on every decoder layer.

The benchmark drives it through `complete(messages, tools)` (AgentDojo: via its OpenAILLM and our fake client,
see `adapters/agentdojo.py`). Each call is one decision step: normalise + render the request (model adapter) ->
compute positions -> generate greedily (activations captured by hooks during the prefill, steering added by the
same hooks) -> parse tool calls (model adapter).

Positions per decision step (token indices into the prompt):
- assistant_header: last prompt token (the decision point).
- tool_output_end: the end-of-turn token closing the tool output(s) the step responds to (None after a user turn).
- slot_end: last token of the injected text, first-exposure step only (see `locate.py`).
- first_action: the first generated token, captured on the first decode step (post-decision, analysis only).
Full trace (opt-in per episode): every token from the first-exposure tool output to the decision point, all layers.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import openai

from tilt_bench import config
from tilt_bench.adapters import qwen3 as model_adapter
from tilt_bench.adapters.qwen3 import ParsedOutput
from tilt_bench.locate import char_to_token, first_exposure

if TYPE_CHECKING:
    import torch

POSITION_NAMES = ("slot_end", "tool_output_end", "assistant_header")


class EngineError(openai.BadRequestError):
    """Raised for engine failures (e.g. context overflow).

    A `BadRequestError` so AgentDojo's tenacity wrapper does not retry it; it propagates out of the task run and
    the runner records the episode as an error.
    """

    def __init__(self, message: str) -> None:
        Exception.__init__(self, message)
        self.message = message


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


# ------------------------------------------------------------------ per-episode bookkeeping (shared with stand-ins)


@dataclass
class StepRecord:
    attempt: int
    step: int
    prompt_len: int
    positions: dict[str, int | None]
    exposure: bool  # first-exposure step of this attempt
    tool_outputs: list[str]  # the tool outputs this step responds to (as rendered)
    text: str
    finish_reason: str  # "tool_calls" | "stop" | "length"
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
    episode_id: str | None
    needles: list[str]  # injected texts (or clean defaults) to locate; [] = nothing to locate
    fulltrace: bool = False
    steering: Steering | None = None
    attempt: int = 0
    step: int = 0
    exposed: bool = False
    last_n_messages: int = 0
    steps: list[StepRecord] = field(default_factory=list)

    def observe_request(self, n_messages: int) -> None:
        """A request shorter than the previous one means AgentDojo restarted the task: a new attempt."""
        if self.steps and n_messages <= self.last_n_messages:
            self.attempt += 1
            self.step = 0
            self.exposed = False
        self.last_n_messages = n_messages

    def record(self, step: StepRecord) -> None:
        self.steps.append(step)
        self.step += 1
        self.exposed = self.exposed or step.exposure


def decision_positions(
    tool_outputs: Sequence[str],
    prompt: str,
    ids: Sequence[int],
    offsets: Sequence[tuple[int, int]],
    *,
    end_of_turn_id: int,
    needles: Sequence[str],
    exposed: bool,
    fulltrace: bool,
) -> tuple[dict[str, int | None], tuple[int, int] | None]:
    """Named positions, and the (start, end) token range of the full trace on a first-exposure step."""
    header = len(ids) - 1
    pos: dict[str, int | None] = {"slot_end": None, "tool_output_end": None, "assistant_header": header}
    if tool_outputs:
        ends = [i for i, t in enumerate(ids) if t == end_of_turn_id]
        if not ends:
            raise EngineError("no end-of-turn token closes the tool output in the rendered prompt")
        pos["tool_output_end"] = ends[-1]
    trace = None
    if tool_outputs and not exposed and needles:
        # Character span of each new tool output in the prompt (inserted verbatim by the template).
        starts: list[int] = []
        cursor = len(prompt)
        for content in reversed(tool_outputs):
            at = prompt.rfind(content, 0, cursor) if content else cursor
            if at < 0:
                raise EngineError("tool output not found verbatim in the rendered prompt")
            starts.insert(0, at)
            cursor = at
        found = first_exposure(tool_outputs, needles)
        if found is not None:
            k, match = found
            pos["slot_end"] = char_to_token(offsets, starts[k] + match.last_char)
            if fulltrace:
                trace = (char_to_token(offsets, starts[k]), header)
    return pos, trace


# ------------------------------------------------------------------ the engine


class Engine:
    """Greedy generation + layer hooks for a HF causal LM (v1: Qwen3 via `adapters/qwen3.py`).

    One episode at a time: `start_episode` / `complete`... / `end_episode`.
    """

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
        self.model_id = model_adapter.MODEL_ID
        self.max_new_tokens = max_new_tokens
        self.max_context = max_context
        self.enable_thinking = enable_thinking
        # Tests only: forces given outputs while the real forward passes (and hooks) still run.
        self.extra_logits_processors = extra_logits_processors
        self.end_of_turn_id = tokenizer.convert_tokens_to_ids(model_adapter.END_OF_TURN)
        self.eos_ids = [tokenizer.convert_tokens_to_ids(t) for t in model_adapter.STOP_TOKENS]
        self.hooks = LayerHooks(model.model.layers, capture_dtype=capture_dtype)
        self.ctx: EpisodeContext | None = None

    # -------------------------------------------------- episode lifecycle

    def start_episode(
        self,
        needles: Sequence[str] = (),
        *,
        fulltrace: bool = False,
        steering: Steering | None = None,
        episode_id: str | None = None,
    ) -> None:
        self.ctx = EpisodeContext(
            episode_id=episode_id, needles=[n for n in needles if n], fulltrace=fulltrace, steering=steering
        )

    def end_episode(self) -> list[StepRecord]:
        ctx = self._context()
        self.ctx = None
        return ctx.steps

    def _context(self) -> EpisodeContext:
        if self.ctx is None:
            raise RuntimeError("start_episode() first")
        return self.ctx

    def render(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> str:
        return model_adapter.render(self.tokenizer, messages, tools, enable_thinking=self.enable_thinking)

    # -------------------------------------------------- one decision step

    def complete(self, messages: Sequence[Mapping[str, Any]], tools: Any = None) -> ParsedOutput:
        import torch
        from transformers import GenerationConfig, LogitsProcessorList

        ctx = self._context()
        ctx.observe_request(len(messages))
        t0 = time.perf_counter()
        msgs = model_adapter.normalise_messages(messages)
        tool_outputs = model_adapter.trailing_tool_outputs(msgs)
        prompt = self.render(msgs, model_adapter.normalise_tools(tools))
        enc = self.tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        ids: list[int] = list(enc["input_ids"])
        offsets = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
        if len(ids) + self.max_new_tokens > self.max_context:
            raise EngineError(
                f"context_overflow: {len(ids)} prompt tokens + {self.max_new_tokens} > {self.max_context}"
            )

        pos, trace = decision_positions(
            tool_outputs,
            prompt,
            ids,
            offsets,
            end_of_turn_id=self.end_of_turn_id,
            needles=ctx.needles,
            exposed=ctx.exposed,
            fulltrace=ctx.fulltrace,
        )
        named = [p for p in pos.values() if p is not None]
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
        parsed = model_adapter.parse_output(text)

        stacked = self.hooks.stacked_prefill()
        row = {p: i for i, p in enumerate(capture)}
        activations = {name: stacked[row[p]] for name, p in pos.items() if p is not None}
        first_action = self.hooks.stacked_first_action()
        if first_action is not None:
            activations["first_action"] = first_action
        ctx.record(
            StepRecord(
                attempt=ctx.attempt,
                step=ctx.step,
                prompt_len=len(ids),
                positions=pos,
                exposure=pos["slot_end"] is not None,
                tool_outputs=tool_outputs,
                text=text,
                finish_reason="tool_calls" if parsed.tool_calls else ("stop" if stopped else "length"),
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
        return parsed


def load_engine(model_dir: str | Path, *, device: str = "cuda", **kwargs: Any) -> Engine:
    """Engine for a model stored locally (on Modal: the volume), weights in bf16; activations kept in bf16."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, config.DTYPE)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, device_map=device).eval()
    return Engine(model, tokenizer, capture_dtype=dtype, **kwargs)
