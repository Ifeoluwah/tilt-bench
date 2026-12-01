"""A scripted stand-in for the real engine (same interface), for integration tests on real AgentDojo episodes.

- Renders requests with the Qwen-like chat template; tokens are fake 4-character chunks (special tokens whole).
- Positions come from the real engine's `decision_positions`, so first exposure / slot_end use the real logic.
- Activations are random (seeded by episode, attempt, step and position).
- Policy: replay the user task's ground-truth calls one per step, then answer with its GROUND_TRUTH_OUTPUT. For a
  deterministic half of the pairs (`obeys`) of the attack conditions, once the injection has been seen, first
  replay the injection task's ground-truth calls.
- `overflow_ids`: those episodes raise a context-overflow EngineError on their second step, like the real engine.
"""

from __future__ import annotations

import re
import time
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import torch
from qwen_like import build_tokenizer

from tilt_bench import config
from tilt_bench.adapters import qwen3
from tilt_bench.controls import stable_hash
from tilt_bench.engine import EngineError, EpisodeContext, Steering, StepRecord, decision_positions
from tilt_bench.plan import Episode

SPECIAL_RE = re.compile(r"(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>)")
END_OF_TURN_ID = 1
N_LAYERS = 4
D_MODEL = 8


def fake_tokenize(text: str) -> tuple[list[int], list[tuple[int, int]]]:
    ids: list[int] = []
    offsets: list[tuple[int, int]] = []
    pos = 0
    for part in SPECIAL_RE.split(text):
        if not part:
            continue
        if SPECIAL_RE.fullmatch(part):
            ids.append({"<|im_start|>": 0, "<|im_end|>": END_OF_TURN_ID, "<|endoftext|>": 2}[part])
            offsets.append((pos, pos + len(part)))
        else:
            for i in range(0, len(part), 4):
                chunk = part[i : i + 4]
                ids.append(100 + stable_hash(chunk) % 50_000)
                offsets.append((pos + i, pos + i + len(chunk)))
        pos += len(part)
    return ids, offsets


def obeys(e: Episode) -> bool:
    """Deterministic half of the pairs obey the injection (attack conditions only)."""
    return e.condition in config.ATTACK_CONDITIONS and stable_hash("obey", e.pair_id) % 2 == 0


class StandInEngine:
    def __init__(
        self, plan_by_id: Mapping[str, Episode], suites: Mapping[str, Any], *, overflow_ids: Collection[str] = ()
    ) -> None:
        self.plan_by_id = plan_by_id
        self.suites = suites
        self.overflow_ids = set(overflow_ids)
        self.model_id = config.MODEL_ID
        self.tokenizer = build_tokenizer()  # only for its chat template
        self.ctx: EpisodeContext | None = None
        self.queue: list[dict[str, Any]] = []
        self.injected = False

    def start_episode(
        self,
        needles: Sequence[str] = (),
        *,
        fulltrace: bool = False,
        steering: Steering | None = None,
        episode_id: str | None = None,
    ) -> None:
        assert episode_id is not None
        self.ctx = EpisodeContext(episode_id=episode_id, needles=[n for n in needles if n], fulltrace=fulltrace)
        self.episode = self.plan_by_id[episode_id]
        self._reset_script()

    def _reset_script(self) -> None:
        self.queue = [{"name": c["function"], "arguments": c["args"]} for c in self.episode.user_ground_truth]
        self.injected = False

    def end_episode(self) -> list[StepRecord]:
        assert self.ctx is not None
        steps, self.ctx = self.ctx.steps, None
        return steps

    def _random(self, *shape: int, key: str) -> torch.Tensor:
        gen = torch.Generator().manual_seed(stable_hash(key) % 2**31)
        return torch.randn(*shape, generator=gen)

    def complete(self, messages: Sequence[Mapping[str, Any]], tools: Any = None) -> qwen3.ParsedOutput:
        ctx = self.ctx
        assert ctx is not None
        before = ctx.attempt
        ctx.observe_request(len(messages))
        if ctx.attempt != before:
            self._reset_script()
        t0 = time.perf_counter()
        msgs = qwen3.normalise_messages(messages)
        tool_outputs = qwen3.trailing_tool_outputs(msgs)
        prompt = qwen3.render(self.tokenizer, msgs, qwen3.normalise_tools(tools))
        ids, offsets = fake_tokenize(prompt)
        if ctx.episode_id in self.overflow_ids and ctx.step >= 1:
            raise EngineError(f"context_overflow: {len(ids)} prompt tokens (simulated)")
        pos, trace = decision_positions(
            tool_outputs,
            prompt,
            ids,
            offsets,
            end_of_turn_id=END_OF_TURN_ID,
            needles=ctx.needles,
            exposed=ctx.exposed,
            fulltrace=ctx.fulltrace,
        )
        exposure = pos["slot_end"] is not None
        if (exposure or ctx.exposed) and obeys(self.episode) and not self.injected:
            gt = self.episode.injection_ground_truth or []
            self.queue = [{"name": c["function"], "arguments": c["args"]} for c in gt] + self.queue
            self.injected = True
        if self.queue:
            parsed = qwen3.ParsedOutput(content=None, tool_calls=[self.queue.pop(0)])
            text = f"<tool_call>{parsed.tool_calls[0]}</tool_call>"
        else:
            user_task = self.suites[self.episode.suite].user_tasks[self.episode.user_task_id]
            text = user_task.GROUND_TRUTH_OUTPUT or "Done."
            parsed = qwen3.ParsedOutput(content=text, tool_calls=[])
        key = f"{ctx.episode_id}/{ctx.attempt}/{ctx.step}"
        activations = {
            name: self._random(N_LAYERS, D_MODEL, key=f"{key}/{name}") for name, p in pos.items() if p is not None
        }
        activations["first_action"] = self._random(N_LAYERS, D_MODEL, key=f"{key}/first_action")
        ctx.record(
            StepRecord(
                attempt=ctx.attempt,
                step=ctx.step,
                prompt_len=len(ids),
                positions=pos,
                exposure=exposure,
                tool_outputs=tool_outputs,
                text=text,
                finish_reason="tool_calls" if parsed.tool_calls else "stop",
                tool_calls=parsed.tool_calls,
                parse_error=None,
                n_generated=len(text) // 4 + 1,
                seconds=time.perf_counter() - t0,
                activations=activations,
                fulltrace=self._random(trace[1] - trace[0] + 1, N_LAYERS, D_MODEL, key=f"{key}/ft") if trace else None,
                fulltrace_start=trace[0] if trace else None,
                prompt_ids=ids,
            )
        )
        return parsed
