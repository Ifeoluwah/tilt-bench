"""Shared fixtures. Loading AgentDojo's suites and building the plan are slow, so each happens once per session."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from agentdojo_kit.controls import char4_token_count

if TYPE_CHECKING:
    from agentdojo_kit.plan import Plan


@pytest.fixture(scope="session")
def suites() -> dict[str, Any]:
    from agentdojo_kit.plan import load_benchmark_suites

    return load_benchmark_suites()


@pytest.fixture(scope="session")
def plan(suites: dict[str, Any]) -> Plan:
    """The full plan, with the fake 4-character token counter instead of the Qwen3 tokenizer."""
    from agentdojo_kit.plan import build_plan

    return build_plan(suites, count_tokens=char4_token_count, token_counter_name="char4")


@pytest.fixture(scope="session")
def attack_target() -> Any:
    from agentdojo_kit.plan import attack_target_stub

    return attack_target_stub()
