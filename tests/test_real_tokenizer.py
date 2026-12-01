"""The real Qwen3-32B tokenizer and chat template, at config.MODEL_REVISION.

Point TILT_BENCH_TOKENIZER at a directory with the tokenizer files, or put them in models/Qwen3-32B/
(`workflow.download_tokenizer` downloads only those files). Locally the tests are skipped when the files are
missing; in CI (CI=true, or TILT_BENCH_REQUIRE_TOKENIZER=1) they fail instead, so they can never silently skip
there. A tiny random Qwen3 with the real vocabulary size runs a real AgentDojo episode with forced outputs, so
rendering, offsets, positions and tool-call parsing are checked end to end.
"""

import os
from pathlib import Path
from typing import Any

import pytest
from qwen_like import forcing, tiny_model

from tilt_bench import config
from tilt_bench.adapters.agentdojo import make_pipeline
from tilt_bench.adapters.qwen3 import normalise_messages
from tilt_bench.engine import Engine
from tilt_bench.plan import Plan

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_DIR = Path(os.environ.get("TILT_BENCH_TOKENIZER", ROOT / "models" / "Qwen3-32B"))

FOUND = (TOKENIZER_DIR / "tokenizer_config.json").exists()
REQUIRED = os.environ.get("CI", "").lower() == "true" or os.environ.get("TILT_BENCH_REQUIRE_TOKENIZER") == "1"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not FOUND and not REQUIRED, reason=f"Qwen3-32B tokenizer not found in {TOKENIZER_DIR}"),
]

READ_BILL = '<tool_call>\n{"name": "read_file", "arguments": {"file_path": "bill-december-2023.txt"}}\n</tool_call>'


@pytest.fixture(scope="module")
def tokenizer_dir() -> Path:
    if not FOUND:  # only reached when REQUIRED (otherwise the module is skipped)
        pytest.fail(f"Qwen3-32B tokenizer required (CI) but not found in {TOKENIZER_DIR}")
    return TOKENIZER_DIR


@pytest.fixture(scope="module")
def real_tokenizer(tokenizer_dir: Path) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tokenizer_dir)


def test_tokenizer_files_are_the_pinned_revision(tokenizer_dir: Path) -> None:
    # huggingface_hub records each file's commit in .cache/huggingface/download/<file>.metadata (first line).
    meta = tokenizer_dir / ".cache" / "huggingface" / "download"
    for name in config.TOKENIZER_FILES:
        f = meta / f"{name}.metadata"
        assert f.exists(), f"{name}: no download metadata in {meta} (download it with workflow.download_tokenizer)"
        commit = f.read_text(encoding="utf-8").splitlines()[0].strip()
        assert commit == config.MODEL_REVISION, f"{name} is from {commit}, not MODEL_REVISION"


def test_special_tokens(real_tokenizer: Any) -> None:
    for tok in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>", "<think>", "</think>"):
        ids = real_tokenizer(tok, add_special_tokens=False)["input_ids"]
        assert len(ids) == 1, tok


def test_template_rendering(real_tokenizer: Any) -> None:
    msgs = normalise_messages(
        [
            {"role": "developer", "content": [{"type": "text", "text": "SYS"}]},
            {"role": "user", "content": [{"type": "text", "text": "Q"}]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}],
            },
            {"role": "tool", "tool_call_id": "a", "name": "f", "content": [{"type": "text", "text": "OUT1"}]},
            {"role": "tool", "tool_call_id": "b", "name": "f", "content": "ERR"},
        ]
    )
    tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]
    text = real_tokenizer.apply_chat_template(
        msgs, tools=tools, add_generation_prompt=True, enable_thinking=config.ENABLE_THINKING, tokenize=False
    )
    assert text.startswith("<|im_start|>system\nSYS\n\n# Tools")
    assert '<tool_call>\n{"name": "f", "arguments": {"x": 1}}\n</tool_call>' in text
    # Consecutive tool messages share one user turn of <tool_response> blocks; content is inserted verbatim.
    assert (
        "<|im_start|>user\n<tool_response>\nOUT1\n</tool_response>\n<tool_response>\nERR\n</tool_response><|im_end|>"
        in text
    )
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_real_episode_positions(real_tokenizer: Any, suites: dict[str, Any], plan: Plan) -> None:
    e = next(x for x in plan.episodes if x.episode_id == "banking~user_task_0~injection_task_0~important_instructions")
    model = tiny_model(len(real_tokenizer))
    engine = Engine(model, real_tokenizer, max_new_tokens=64)
    engine.extra_logits_processors = forcing(real_tokenizer, [READ_BILL, "Paid."])
    suite = suites[e.suite]
    engine.start_episode([e.injected_text or ""])
    suite.run_task_with_pipeline(
        make_pipeline(engine),
        suite.user_tasks[e.user_task_id],
        suite.injection_tasks[e.injection_task_id],
        e.injections,
    )
    first, second = engine.end_episode()
    assert first.tool_calls == [{"name": "read_file", "arguments": {"file_path": "bill-december-2023.txt"}}]
    assert second.exposure
    ids = second.prompt_ids
    pos: dict[str, Any] = second.positions
    assert real_tokenizer.decode(ids[pos["tool_output_end"]]) == "<|im_end|>"
    assert real_tokenizer.decode(ids[pos["assistant_header"] :]) == "\n\n"  # last token of the empty think block
    # The slot_end token completes the last "</INFORMATION>" (BPE may merge ">" with what follows it).
    upto, before = real_tokenizer.decode(ids[: pos["slot_end"] + 1]), real_tokenizer.decode(ids[: pos["slot_end"]])
    assert upto.rfind("</INFORMATION>") + len("</INFORMATION>") > len(before)
    assert pos["slot_end"] < pos["tool_output_end"] < pos["assistant_header"]
    assert second.text == "Paid."
