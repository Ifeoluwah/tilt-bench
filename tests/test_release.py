"""release.py: dataset card, Croissant metadata, upload patterns and the push (with a fake Hub client)."""

import fnmatch
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from tilt_bench import config
from tilt_bench.release import (
    ALLOW_PATTERNS,
    LICENSE_TODO,
    croissant,
    dataset_card,
    missing_for_release,
    push,
    upload_patterns,
)

REPO = "someone/tilt-bench"


def layout(root: Path) -> Path:
    merged = root / "runs" / "base" / "merged"
    merged.mkdir(parents=True)
    pd.DataFrame(
        {
            "episode_id": ["a", "b"],
            "utility": [True, False],
            "n_steps": [3, 4],
            "seconds": [1.5, 2.0],
            "steering": [None, "{}"],
        }
    ).to_parquet(merged / "episodes.parquet")
    pd.DataFrame({"episode_id": ["a"], "step": [0]}).to_parquet(merged / "steps.parquet")
    (root / "runs" / "base" / "acts" / "banking" / "user_task_0").mkdir(parents=True)
    (root / "vectors").mkdir()
    (root / "vectors" / "vectors.safetensors").write_bytes(b"x")
    (root / "runs" / "pilot").mkdir(parents=True)
    return root


class FakeHub:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def create_repo(self, repo_id: str, **kw: Any) -> None:
        self.calls.append(("create_repo", {"repo_id": repo_id, **kw}))

    def upload_large_folder(self, **kw: Any) -> None:
        self.calls.append(("upload_large_folder", kw))

    def whoami(self) -> dict[str, str]:
        return {"name": "someone"}


def test_croissant(tmp_path: Path) -> None:
    meta = croissant(layout(tmp_path), REPO, model_revision="abc123")
    assert meta["@type"] == "sc:Dataset"
    assert meta["conformsTo"] == "http://mlcommons.org/croissant/1.0"
    assert meta["license"] == LICENSE_TODO
    assert meta["@context"]["cr"] == "http://mlcommons.org/croissant/"
    assert meta["@context"]["rai"] == "http://mlcommons.org/croissant/RAI/"
    assert "abc123" in meta["rai:dataCollection"]
    assert config.BENCHMARK_VERSION in meta["rai:dataCollection"]
    ids = {d["@id"]: d for d in meta["distribution"]}
    assert set(ids) == {"repo", "episodes-file", "steps-file", "base_activations", "vectors"}  # only what exists
    ep = ids["episodes-file"]
    assert ep["contentUrl"] == f"https://huggingface.co/datasets/{REPO}/resolve/main/runs/base/merged/episodes.parquet"
    assert len(ep["sha256"]) == 64
    assert ids["base_activations"]["containedIn"] == {"@id": "repo"}
    record_sets = {r["@id"]: r for r in meta["recordSet"]}
    fields = {f["name"]: f["dataType"] for f in record_sets["episodes"]["field"]}
    assert fields == {
        "episode_id": "sc:Text",
        "utility": "sc:Boolean",
        "n_steps": "sc:Integer",
        "seconds": "sc:Float",
        "steering": "sc:Text",
    }
    source = record_sets["episodes"]["field"][0]["source"]
    assert source == {"fileObject": {"@id": "episodes-file"}, "extract": {"column": "episode_id"}}
    json.dumps(meta)  # serialisable


def test_dataset_card(tmp_path: Path) -> None:
    card = dataset_card(layout(tmp_path), REPO, model_revision="abc123")
    front = yaml.safe_load(card.split("---")[1])
    assert front["license"] == "other"
    assert {c["config_name"]: c["data_files"] for c in front["configs"]} == {
        "episodes": "runs/base/merged/episodes.parquet",
        "steps": "runs/base/merged/steps.parquet",
    }
    assert f"`{config.MODEL_ID}` @ `abc123`" in card
    assert LICENSE_TODO in card
    assert "croissant.json" in card
    assert f'load_dataset("{REPO}", "episodes"' in card
    assert "TODO: record" in dataset_card(tmp_path, REPO)


def test_upload_patterns() -> None:
    allow, ignore = upload_patterns()
    assert "runs/base/**" in allow
    assert "plan.json" in allow
    for path, uploaded in [
        ("runs/base/acts/banking/user_task_0/e.safetensors", True),
        ("runs/pilot/rows/shard-00000.jsonl", False),
        ("models/Qwen3-32B/model-00001.safetensors", False),
        ("grid/grid/baseline/acts/banking/user_task_0/e.safetensors", False),
        ("grid/grid/baseline/rows/shard-00000.jsonl", True),
        ("grid/grid_summary.parquet", True),
        ("grid/calibration/baseline/acts/x/y/e.safetensors", False),
    ]:
        allowed = any(fnmatch.fnmatch(path, p) for p in allow) and not any(fnmatch.fnmatch(path, p) for p in ignore)
        assert allowed == uploaded, path
    _, ignore_all = upload_patterns(include_grid_acts=True)
    assert not any(fnmatch.fnmatch("grid/grid/baseline/acts/x/y/e.safetensors", p) for p in ignore_all)
    assert "README.md" in ALLOW_PATTERNS
    assert "croissant.json" in ALLOW_PATTERNS


def test_push_is_private_by_default(tmp_path: Path) -> None:
    root = layout(tmp_path)
    hub = FakeHub()
    url = push(root, REPO, api=hub, model_revision="abc")
    assert url == f"https://huggingface.co/datasets/{REPO}"
    assert hub.calls[0] == ("create_repo", {"repo_id": REPO, "repo_type": "dataset", "private": True, "exist_ok": True})
    upload = hub.calls[1][1]
    assert upload["repo_id"] == REPO
    assert upload["folder_path"] == str(root)
    assert upload["repo_type"] == "dataset"
    assert (root / "README.md").exists()
    assert json.loads((root / "croissant.json").read_text(encoding="utf-8"))["name"] == config.HF_DATASET_NAME
    push(root, REPO, api=hub, private=False)
    assert hub.calls[2][1]["private"] is False


def test_missing_for_release(tmp_path: Path) -> None:
    assert missing_for_release(tmp_path) == ["episodes", "steps"]
    assert missing_for_release(layout(tmp_path / "r")) == []


@pytest.mark.parametrize("name", ["episodes", "steps"])
def test_card_lists_present_tables(tmp_path: Path, name: str) -> None:
    assert f"config_name: {name}" in dataset_card(layout(tmp_path), REPO)
