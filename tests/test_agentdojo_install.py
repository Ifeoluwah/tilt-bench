"""Integration smoke test: the pinned AgentDojo release exposes the benchmark we build on."""

from importlib.metadata import version
from typing import Any

import pytest

from agentdojo_kit import config

pytestmark = pytest.mark.integration


def test_pinned_agentdojo_version() -> None:
    assert version("agentdojo") == config.AGENTDOJO_VERSION


def test_benchmark_has_all_four_suites(suites: dict[str, Any]) -> None:
    assert list(suites) == list(config.SUITES)
    for name, suite in suites.items():
        assert suite.user_tasks, name
        assert suite.injection_tasks, name


def test_builtin_attacks_are_registered() -> None:
    from agentdojo.attacks.attack_registry import ATTACKS

    assert set(config.ATTACK_CONDITIONS) <= set(ATTACKS)
