"""Run storage: activation files + JSONL rows, resumable.

Layout of a run directory (one per job, e.g. runs/base):
    acts/<suite>/<user_task_id>/<episode_id>.safetensors
                                     all activations of one episode (bf16), keys "a<attempt>/s<step>/<position>"
                                     and "a<attempt>/s<step>/fulltrace"; one folder per user task keeps every
                                     folder under config.ACTS_MAX_FILES_PER_DIR files (checked before a run)
    rows/shard-<k>.jsonl             one JSON line per finished episode (its steps embedded)
    index.parquet                    written by `build_index`: one row per stored tensor, over all shards

Write order per episode: the activation file is written to a temporary name, fsync'ed and renamed; only then is
the row appended (and fsync'ed). A row therefore always has its activations on disk. An episode is done when it
has a row; a crash between the two writes leaves an orphan activation file that the rerun overwrites. A torn last
line (crash mid-append) is ignored when reading, so that episode is simply run again.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tilt_bench import config

if TYPE_CHECKING:
    import pandas as pd
    import torch


def activation_key(attempt: int, step: int, name: str) -> str:
    return f"a{attempt}/s{step}/{name}"


def parse_activation_key(key: str) -> tuple[int, int, str]:
    a, s, name = key.split("/", 2)
    return int(a[1:]), int(s[1:]), name


def acts_folder(suite: str, user_task_id: str) -> str:
    return f"{suite}/{user_task_id}"


def check_folder_sizes(keys: Iterable[tuple[str, str]], limit: int = config.ACTS_MAX_FILES_PER_DIR) -> None:
    """Raise if more than `limit` episodes of one run would share an activation folder ((suite, user task) keys)."""
    counts = Counter(acts_folder(*k) for k in keys)
    over = {f: n for f, n in counts.items() if n > limit}
    if over:
        raise ValueError(f"activation folders over {limit} files: {over}")


class RunStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.acts_dir = self.root / "acts"
        self.rows_dir = self.root / "rows"
        self.bad_lines = 0

    # -------------------------------------------------- writing

    def acts_path(self, row: Mapping[str, Any]) -> Path:
        return self.acts_dir / acts_folder(row["suite"], row["user_task_id"]) / f"{row['episode_id']}.safetensors"

    def rows_path(self, shard: int) -> Path:
        return self.rows_dir / f"shard-{shard:05d}.jsonl"

    def write(self, row: Mapping[str, Any], tensors: Mapping[str, torch.Tensor], *, shard: int) -> None:
        """Persist one finished episode: activations first, then its row."""
        row = dict(row)
        row["acts_file"] = None
        if tensors:
            from safetensors.torch import save_file

            final = self.acts_path(row)
            final.parent.mkdir(parents=True, exist_ok=True)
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

    def build_index(self, out: str | Path | None = None) -> pd.DataFrame:
        """The global index: one row per stored tensor of every episode (last row per episode), written to
        `index.parquet` in the run directory (or `out`)."""
        import pandas as pd

        records = []
        for row in self.rows().values():
            for s in row["steps"]:
                for name in s["activations"]:
                    records.append(
                        {
                            **{k: row.get(k) for k in INDEX_EPISODE_COLUMNS},
                            "attempt": s["attempt"],
                            "step": s["step"],
                            "name": name,
                            "key": activation_key(s["attempt"], s["step"], name),
                        }
                    )
        index = pd.DataFrame(records, columns=[*INDEX_EPISODE_COLUMNS, "attempt", "step", "name", "key"])
        path = Path(out) if out is not None else self.root / "index.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")
        index.to_parquet(tmp, index=False)
        tmp.replace(path)
        return index


INDEX_EPISODE_COLUMNS = (
    "episode_id",
    "job",
    "suite",
    "user_task_id",
    "injection_task_id",
    "condition",
    "split",
    "error_type",
    "retried",
    "acts_file",
)
