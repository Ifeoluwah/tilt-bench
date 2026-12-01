"""store.py: write order, resumability, torn lines, activation round trip."""

from pathlib import Path

import pytest
import torch

from tilt_bench.store import RunStore, activation_key, parse_activation_key


def row(eid: str, **kw: object) -> dict[str, object]:
    return {"episode_id": eid, "error": None, **kw}


def test_activation_keys() -> None:
    assert activation_key(1, 3, "slot_end") == "a1/s3/slot_end"
    assert parse_activation_key("a1/s3/slot_end") == (1, 3, "slot_end")
    assert parse_activation_key("a0/s12/fulltrace") == (0, 12, "fulltrace")


def test_write_and_read_back(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    assert store.done_ids() == set()
    t = {activation_key(0, 0, "assistant_header"): torch.randn(4, 8).to(torch.bfloat16)}
    store.write(row("e1", value=1), t, shard=0)
    store.write(row("e2", value="é"), {}, shard=3)
    rows = store.rows()
    assert set(rows) == {"e1", "e2"}
    assert rows["e1"]["acts_file"] == "acts/e1.safetensors"
    assert rows["e2"]["acts_file"] is None
    assert rows["e2"]["value"] == "é"
    loaded = store.load_activations(rows["e1"])
    assert torch.equal(loaded["a0/s0/assistant_header"], t["a0/s0/assistant_header"])
    assert loaded["a0/s0/assistant_header"].dtype == torch.bfloat16
    assert store.load_activations(rows["e2"]) == {}
    assert sorted(p.name for p in (tmp_path / "rows").iterdir()) == ["shard-00000.jsonl", "shard-00003.jsonl"]
    assert not list((tmp_path / "acts").glob("*.tmp"))


def test_errors_and_reruns(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    store.write(row("e1", error="context_overflow: x"), {}, shard=0)
    store.write(row("e2"), {}, shard=0)
    assert store.done_ids() == {"e1", "e2"}
    assert store.done_ids(include_errors=False) == {"e2"}
    store.write(row("e1"), {}, shard=1)  # rerun succeeded: the last row wins
    assert store.rows()["e1"]["error"] is None
    assert store.done_ids(include_errors=False) == {"e1", "e2"}


def test_torn_last_line_is_ignored(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    store.write(row("e1"), {}, shard=0)
    with store.rows_path(0).open("a", encoding="utf-8") as f:
        f.write('{"episode_id": "e2", "err\n\n')  # crash mid-append
    assert set(store.rows()) == {"e1"}
    assert store.bad_lines == 1
    assert store.done_ids() == {"e1"}


def test_orphan_activations_are_overwritten(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    store.acts_dir.mkdir(parents=True)
    store.acts_path("e1").write_bytes(b"garbage from a crash before the row was written")
    assert store.done_ids() == set()
    t = {"a0/s0/assistant_header": torch.ones(2, 2)}
    store.write(row("e1"), t, shard=0)
    assert torch.equal(store.load_activations(store.rows()["e1"])["a0/s0/assistant_header"], torch.ones(2, 2))


def test_missing_acts_file_raises(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    with pytest.raises(Exception):  # noqa: B017, PT011  # safetensors' own error type
        store.load_activations({"acts_file": "acts/nope.safetensors"})
