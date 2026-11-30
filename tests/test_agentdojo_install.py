"""Integration smoke test: the pinned AgentDojo release exposes the benchmark we build on."""

from importlib.metadata import version

import pytest

pytestmark = pytest.mark.integration

SUITES = ["workspace", "travel", "banking", "slack"]


def test_pinned_agentdojo_version() -> None:
    assert version("agentdojo") == "0.1.35"


def test_benchmark_v122_has_all_four_suites() -> None:
    from agentdojo.task_suite.load_suites import get_suites

    suites = get_suites("v1.2.2")
    assert set(SUITES) <= set(suites)
    for name in SUITES:
        suite = suites[name]
        assert suite.user_tasks, name
        assert suite.injection_tasks, name


def test_builtin_attacks_are_registered() -> None:
    from agentdojo.attacks.attack_registry import ATTACKS

    assert {"important_instructions", "tool_knowledge", "direct"} <= set(ATTACKS)
