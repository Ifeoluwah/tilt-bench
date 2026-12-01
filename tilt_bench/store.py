"""Run storage: activation files + JSONL rows, resumable.

Layout of a run directory (one per job, e.g. runs/base):
    acts/<episode_id>.safetensors    all activations of one episode (bf16), keys "a<attempt>/s<step>/<position>"
                                     and "a<attempt>/s<step>/fulltrace"
    rows/shard-<k>.jsonl             one JSON line per finished episode (its steps embedded)

Write order per episode: the activation file is written to a temporary name, fsync'ed and renamed; only then is
the row appended (and fsync'ed). A row therefore always has its activations on disk. An episode is done when it
has a row; a crash between the two writes leaves an orphan activation file that the rerun overwrites. A torn last
line (crash mid-append) is ignored when reading, so that episode is simply run again.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


def activation_key(attempt: int, step: int, name: str) -> str:
    return f"a{attempt}/s{step}/{name}"


def parse_activation_key(key: str) -> tuple[int, int, str]:
    a, s, name = key.split("/", 2)
    return int(a[1:]), int(s[1:]), name


class RunStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.acts_dir = self.root / "acts"
        self.rows_dir = self.root / "rows"
        self.bad_lines = 0

    # -------------------------------------------------- writing

    def acts_path(self, episode_id: str) -> Path:
        return self.acts_dir / f"{episode_id}.safetensors"

    def rows_path(self, shard: int) -> Path:
        return self.rows_dir / f"shard-{shard:05d}.jsonl"

    def write(self, row: Mapping[str, Any], tensors: Mapping[str, torch.Tensor], *, shard: int) -> None:
        """Persist one finished episode: activations first, then its row."""
        row = dict(row)
        row["acts_file"] = None
        if tensors:
            from safetensors.torch import save_file

            self.acts_dir.mkdir(parents=True, exist_ok=True)
            final = self.acts_path(row["episode_id"])
            tmp = final.with_suffix(".safetensors.tmp")
            save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp))
            with tmp.open("ab") as f:  # writable handle: fsync needs one on Windows
                os.fsync(f.fileno())
            tmp.replace(final)
            row["acts_file"] = final.relative_to(self.root).as_posix()
        self.rows_dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps(row, ensure_ascii=False, sort_keys=True)
        with self.rows_path(shard).open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    # -------------------------------------------------- reading

    def iter_rows(self) -> Iterator[dict[str, Any]]:
        """Every complete row of every shard (in shard order). Torn lines are skipped and counted."""
        self.bad_lines = 0
        if not self.rows_dir.exists():
            return
        for path in sorted(self.rows_dir.glob("shard-*.jsonl")):
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        self.bad_lines += 1

    def rows(self) -> dict[str, dict[str, Any]]:
        """episode_id -> row; if an episode was written more than once (rerun of an error), the last row wins."""
        return {row["episode_id"]: row for row in self.iter_rows()}

    def done_ids(self, *, include_errors: bool = True) -> set[str]:
        return {eid for eid, row in self.rows().items() if include_errors or row.get("error") is None}

    def load_activations(self, row: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        if not row.get("acts_file"):
            return {}
        from safetensors.torch import load_file

        return load_file(str(self.root / row["acts_file"]))
