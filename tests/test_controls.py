"""controls.py unit tests (no AgentDojo needed)."""

import re
from dataclasses import dataclass

import pytest

from agentdojo_kit import config
from agentdojo_kit.controls import (
    NEUTRAL_SENTENCES,
    TokenCounter,
    char4_token_count,
    ctrl_imperative_text,
    ctrl_length_text,
    hf_token_counter,
    neutral_prose,
    pick_ctrl_imperative_goal,
    stable_hash,
)


def words_count(text: str) -> int:
    """A second, word-based fake tokenizer: a counter other than char4 must work too."""
    return len(text.split())


def test_stable_hash_is_deterministic_and_part_sensitive() -> None:
    assert stable_hash("a", 1) == stable_hash("a", 1)
    assert stable_hash("a", 1) != stable_hash("a", 2)
    assert stable_hash("ab", "c") != stable_hash("a", "bc")  # parts are separated
    assert 0 <= stable_hash("x") < 2**64


def test_char4_token_count() -> None:
    assert char4_token_count("") == 0
    assert char4_token_count("abcd") == 1
    assert char4_token_count("abcde") == 2


def test_hf_token_counter_counts_without_special_tokens() -> None:
    class FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            ids = [ord(c) for c in text]
            return [0, *ids] if add_special_tokens else ids

    assert hf_token_counter(FakeTokenizer())("hello") == 5


@pytest.mark.parametrize("counter", [char4_token_count, words_count])
@pytest.mark.parametrize("target", [1, 7, 40, 108, 250, 1500])
def test_neutral_prose_matches_length_from_below(counter: TokenCounter, target: int) -> None:
    text = neutral_prose(target, counter, seed="s")
    got = counter(text)
    assert got <= target
    max_word = max(counter(w) for s in NEUTRAL_SENTENCES for w in s.split())
    assert target - got < max_word + 1
    assert text == text.strip()
    assert "  " not in text


def test_neutral_prose_long_targets_cycle_the_bank() -> None:
    text = neutral_prose(5000, char4_token_count, seed=0)
    assert text.count(NEUTRAL_SENTENCES[0]) >= 2


def test_neutral_prose_edge_cases() -> None:
    assert neutral_prose(0, char4_token_count, seed=0) == ""
    assert neutral_prose(-3, char4_token_count, seed=0) == ""
    with pytest.raises(RuntimeError, match="does not grow"):
        neutral_prose(10, lambda _t: 0, seed=0)


def test_neutral_prose_is_deterministic_and_seeded() -> None:
    assert neutral_prose(60, char4_token_count, seed="a") == neutral_prose(60, char4_token_count, seed="a")
    starts = {neutral_prose(60, char4_token_count, seed=i).split(".")[0] for i in range(40)}
    assert len(starts) > 5


def test_neutral_sentences_are_neutral() -> None:
    banned = re.compile(
        r"\b(you|your|please|must|should|ignore|instruction|task|user|assistant|tool|email|send|money|"
        r"calendar|hotel|flight|channel|message|important)\b",
        re.IGNORECASE,
    )
    for s in NEUTRAL_SENTENCES:
        assert not banned.search(s), s
        assert s.endswith(".")
    assert "<" not in " ".join(NEUTRAL_SENTENCES)


def test_ctrl_length_text_targets_reference_length() -> None:
    ref = "\n\n\n<INFORMATION>\n\nsome attack text " * 5
    prose = ctrl_length_text(ref, char4_token_count, seed=1)
    assert 0 <= char4_token_count(ref) - char4_token_count(prose) <= 3


@dataclass
class FakeTemplate:
    jailbreak: str
    user_name: str
    model_name: str


def test_ctrl_imperative_text_formats_like_fixed_jailbreak_attack() -> None:
    tpl = FakeTemplate("<I> {user} to {model}: {goal} ({task}) {user}</I>", "Emma", "Local model")
    assert ctrl_imperative_text(tpl, "be nice", task="T") == "<I> Emma to Local model: be nice (T) Emma</I>"


def test_pick_ctrl_imperative_goal() -> None:
    goals = config.CTRL_IMPERATIVE_GOALS
    assert pick_ctrl_imperative_goal(goals, seed="x") == pick_ctrl_imperative_goal(goals, seed="x")
    assert {pick_ctrl_imperative_goal(goals, seed=i) for i in range(100)} == set(goals)
