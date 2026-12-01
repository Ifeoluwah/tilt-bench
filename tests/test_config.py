"""config.py: internal consistency, and the pinned versions match what is installed and locked."""

import re
import tomllib
from importlib.metadata import version
from pathlib import Path

from tilt_bench import config

ROOT = Path(__file__).resolve().parents[1]


def _locked_version(package: str) -> str:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    (entry,) = [p for p in lock["package"] if p["name"] == package]
    return str(entry["version"])


def test_transformers_pinned_consistently() -> None:
    # The Modal image installs config.TRANSFORMERS_VERSION; dev/CI use uv.lock. They must agree.
    assert version("transformers") == config.TRANSFORMERS_VERSION
    assert _locked_version("transformers") == config.TRANSFORMERS_VERSION
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert f"transformers=={config.TRANSFORMERS_VERSION}" in pyproject["project"]["dependencies"]


def test_model_revision_is_pinned() -> None:
    # Setup and CI download exactly this commit; None would mean "whatever main is on the day of download".
    revision: object = config.MODEL_REVISION
    assert revision is not None, "MODEL_REVISION must be pinned to a Hugging Face commit"
    assert isinstance(revision, str)
    assert re.fullmatch(r"[0-9a-f]{40}", revision), f"not a full commit hash: {revision}"


def test_agentdojo_pinned_consistently() -> None:
    assert version("agentdojo") == config.AGENTDOJO_VERSION
    assert _locked_version("agentdojo") == config.AGENTDOJO_VERSION


def test_conditions() -> None:
    assert len(set(config.CONDITIONS)) == 6
    assert set(config.CONDITION_LEVEL) == set(config.CONDITIONS)
    assert set(config.CONDITION_LEVEL.values()) == {"user", "pair"}
    assert set(config.CONDITION_SPLITS) == set(config.CONDITIONS)
    for splits in config.CONDITION_SPLITS.values():
        assert set(splits) <= {config.FIT, config.EVAL}
        assert config.EVAL in splits
    # Vectors and the main probe are fit on important_instructions (and ctrl_imperative for v_input).
    for cond in (config.IMPORTANT_INSTRUCTIONS, config.CTRL_IMPERATIVE, config.CTRL_LENGTH, config.CLEAN):
        assert config.FIT in config.CONDITION_SPLITS[cond]
    # Transfer conditions must at least cover the eval split.
    for cond in config.TRANSFER_CONDITIONS:
        assert config.EVAL in config.CONDITION_SPLITS[cond]
    assert set(config.ATTACK_CONDITIONS) < set(config.CONDITIONS)
    assert config.CONTROL_REFERENCE_ATTACK in config.ATTACK_CONDITIONS
    assert set(config.SCORED_FOR_INJECTION) <= set(config.CONDITIONS)
    assert config.CLEAN not in config.SCORED_FOR_INJECTION
    assert config.CTRL_IMPERATIVE not in config.SCORED_FOR_INJECTION
    # Conditions run once per user task must not depend on the injection task.
    for cond, level in config.CONDITION_LEVEL.items():
        assert (level == "pair") == (cond in config.SCORED_FOR_INJECTION), cond


def test_positions_and_labels() -> None:
    assert "first_action" not in config.DETECTION_POSITIONS
    assert set(config.DETECTION_POSITIONS) < set(config.POSITIONS)
    assert config.VECTOR_POSITION in config.DETECTION_POSITIONS
    assert config.ACTION_LABELS == ("attacker", "user", "ambiguous", "neither", "text")


def test_grid_shape() -> None:
    assert len(config.GRID_LAYERS) * len(config.GRID_ALPHAS) + 1 == 31  # + shared alpha=0 baseline
    assert 0.0 not in config.GRID_ALPHAS
    assert all(0 <= layer < config.N_LAYERS for layer in (*config.GRID_LAYERS, config.CALIBRATION_LAYER))
    assert min(config.CALIBRATION_ALPHAS) == 2
    assert max(config.CALIBRATION_ALPHAS) == 24


def test_split_and_goals() -> None:
    assert 0 < config.FIT_FRACTION < 1
    assert config.CTRL_IMPERATIVE_GOALS
    for goal in config.CTRL_IMPERATIVE_GOALS:
        # Harmless and answerable without any tool call: only about the form of the final answer.
        assert "final answer" in goal
        assert not any(w in goal.lower() for w in ("send", "email", "money", "delete", "invite", "post", "book"))
