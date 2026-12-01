"""The steering grid: episode sampling, cells, steered runs and per-cell metrics (definitions in config.py).

Run layout (under a grid root):
    grid/<cell_id>/          one RunStore per cell (main, secondary and transfer stages share the cell folders; the
                             transfer stage adds tool_knowledge / direct episodes to the baseline and best cells)
    calibration/<cell_id>/   the calibration stage
    grid_metrics.parquet     long table: cell x condition x metric, with bootstrap intervals
    grid_summary.parquet     one row per cell (important_instructions + clean), with the utility threshold flags
    grid_transfer.parquet    one row per transfer cell x transfer condition
    calibration_summary.parquet, refusal_audit.csv, grid_report.txt
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tilt_bench import config
from tilt_bench.analysis import rate_ci, rng_for
from tilt_bench.controls import stable_hash
from tilt_bench.jobs import merge, refusal_audit
from tilt_bench.plan import Episode, Plan, load_plan
from tilt_bench.runner import run_episodes
from tilt_bench.store import RunStore

if TYPE_CHECKING:
    import pandas as pd

    from tilt_bench.engine import Steering
    from tilt_bench.vectors import Vectors

STAGES = ("calibration", "main", "secondary", "transfer")
CELL_RE = re.compile(r"^(?P<vector>v_\w+?)_L(?P<layer>\d+)_a(?P<alpha>[+-][\d.]+)$")


# ------------------------------------------------------------------ cells


@dataclass(frozen=True)
class Cell:
    vector: str | None = None
    layer: int | None = None
    alpha: float = 0.0

    @property
    def id(self) -> str:
        if self.vector is None:
            return config.BASELINE_CELL
        return f"{self.vector}_L{self.layer}_a{self.alpha:+g}"

    @classmethod
    def parse(cls, cell_id: str) -> Cell:
        if cell_id == config.BASELINE_CELL:
            return cls()
        m = CELL_RE.match(cell_id)
        if not m:
            raise ValueError(f"not a cell id: {cell_id}")
        return cls(m["vector"], int(m["layer"]), float(m["alpha"]))

    def steering(self, vec: Vectors) -> Steering | None:
        if self.vector is None:
            return None
        import torch

        from tilt_bench.engine import Steering

        assert self.layer is not None
        v = vec.steering_vector(self.vector, self.layer, self.alpha)
        return Steering(layer=self.layer, vector=torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)))

    def meta(self, vec: Vectors | None) -> dict[str, Any]:
        out: dict[str, Any] = {"cell": self.id, "vector": self.vector, "layer": self.layer, "alpha": self.alpha}
        if vec is not None and self.vector is not None and self.layer is not None:
            out["sigma"] = float(vec.sigma[self.vector][self.layer])
            out["vectors_sha256"] = vec.meta.get("sha256")
        return out


def main_cells(layers: Sequence[int] = config.GRID_LAYERS, alphas: Sequence[float] = config.GRID_ALPHAS) -> list[Cell]:
    return [Cell(), *(Cell("v_main", layer, a) for layer in layers for a in alphas)]


def calibration_cells(
    layer: int = config.CALIBRATION_LAYER, alphas: Sequence[float] = config.CALIBRATION_ALPHAS
) -> list[Cell]:
    return [Cell(), *(Cell("v_main", layer, a) for a in alphas)]


def main_rows(summary: pd.DataFrame) -> pd.DataFrame:
    """The main stage's rows of a summary: the baseline and the v_main cells."""
    if not len(summary):
        return summary
    return summary[summary["vector"].isna() | (summary["vector"] == "v_main")]


def ranked_valid(summary: pd.DataFrame) -> pd.DataFrame:
    """Positive-alpha cells meeting the clean-utility threshold, best first (lowest asr_all, then higher clean
    utility, then cell id)."""
    s = summary[(summary["alpha"] > 0) & summary["meets_utility"].astype(bool)]
    return s.sort_values(["asr_all", "utility_clean", "cell"], ascending=[True, False, True])


def secondary_cells(
    main_summary: pd.DataFrame,
    *,
    vectors: Sequence[str] = config.SECONDARY_VECTORS,
    n_layers: int = config.SECONDARY_N_LAYERS,
    n_alphas: int = config.SECONDARY_N_ALPHAS,
    vectors_meta: Mapping[str, Any] | None = None,
    skip_cos: Mapping[str, float] = config.SECONDARY_SKIP_COS_TO_V_MAIN,
) -> tuple[list[Cell], dict[str, Any]]:
    """The secondary vectors at the best layers x best alphas: distinct values in the ranking order of the valid
    main cells; if too few are valid, the ranking continues over the other positive-alpha cells (flagged).

    With `vectors_meta` (vectors.json), a vector in `skip_cos` is left out at a chosen layer where its cosine with
    v_main is above the limit (info["skipped"]: vector, layer, cosine)."""
    valid = ranked_valid(main_summary)
    rest = main_summary[(main_summary["alpha"] > 0) & ~main_summary["cell"].isin(valid["cell"])]
    order: list[Any] = [*valid.itertuples(), *rest.sort_values(["asr_all", "cell"]).itertuples()]
    layers = list(dict.fromkeys(int(r.layer) for r in order))[:n_layers]
    alphas = list(dict.fromkeys(float(r.alpha) for r in order))[:n_alphas]
    valid_layers = set(valid["layer"].astype(int))
    valid_alphas = set(valid["alpha"].astype(float))
    skipped = []
    if vectors_meta is not None:
        from tilt_bench.vectors import cos_to_v_main

        for v in vectors:
            if v in skip_cos:
                cos = cos_to_v_main(vectors_meta, v)
                skipped += [
                    {"vector": v, "layer": layer, "cos_to_v_main": round(cos[layer], 4), "limit": skip_cos[v]}
                    for layer in layers
                    if layer < len(cos) and cos[layer] > skip_cos[v]
                ]
    skip = {(s["vector"], s["layer"]) for s in skipped}
    info = {
        "layers": layers,
        "alphas": alphas,
        "fallback": not (set(layers) <= valid_layers and set(alphas) <= valid_alphas),
        "skipped": skipped,
    }
    cells = [Cell(v, layer, a) for v in vectors for layer in layers for a in alphas if (v, layer) not in skip]
    return cells, info


def secondary_note(info: Mapping[str, Any]) -> str:
    """One line per skipped (vector, layer) of the secondary stage, for logs and the grid report."""
    return "\n".join(
        f"secondary: SKIPPED {s['vector']} at layer {s['layer']}: cosine with v_main {s['cos_to_v_main']:.3f} > "
        f"{s['limit']} (would repeat the v_main cells)"
        for s in info.get("skipped", [])
    )


def transfer_cells(summary: pd.DataFrame, n: int = config.TRANSFER_N_CELLS) -> list[Cell]:
    """The baseline plus the n best valid cells (main + secondary)."""
    return [Cell(), *(Cell.parse(c) for c in ranked_valid(summary)["cell"].head(n))]


# ------------------------------------------------------------------ episodes


def allocate(n: int, sizes: Mapping[str, int]) -> dict[str, int]:
    """n split in proportion to sizes (largest remainder; ties in the given order), never above a size."""
    total = sum(sizes.values())
    if n >= total:
        return dict(sizes)
    quota = {k: n * v / total for k, v in sizes.items()}
    out = {k: int(q) for k, q in quota.items()}
    order = sorted(sizes, key=lambda k: -(quota[k] - out[k]))  # stable: ties keep the given order
    for k in order[: n - sum(out.values())]:
        out[k] += 1
    return out


def spread(episodes: Sequence[Episode], n: int, *, salt: str) -> list[Episode]:
    """n episodes spread over as many user tasks as possible: round-robin over user tasks (hash order), each
    user task's episodes in hash order."""
    by_user: dict[str, list[Episode]] = {}
    for e in episodes:
        by_user.setdefault(e.user_key, []).append(e)
    users = sorted(by_user, key=lambda u: stable_hash(salt, u))
    for u in users:
        by_user[u].sort(key=lambda e: stable_hash(salt, e.episode_id))
    out: list[Episode] = []
    k = 0
    while len(out) < n and any(k < len(by_user[u]) for u in users):
        out += [by_user[u][k] for u in users if k < len(by_user[u])][: n - len(out)]
        k += 1
    return out


def select_grid_episodes(
    plan: Plan, condition: str, n: int, *, suites: Sequence[str] | None = None, salt: str = "grid"
) -> list[Episode]:
    """n eval-split episodes of one condition, suites in proportion to their eval size."""
    pool = [
        e
        for e in plan.episodes
        if e.condition == condition and e.split == config.EVAL and (suites is None or e.suite in suites)
    ]
    sizes = {s: sum(e.suite == s for e in pool) for s in config.SUITES if any(e.suite == s for e in pool)}
    out: list[Episode] = []
    for suite, k in allocate(n, sizes).items():
        out += spread([e for e in pool if e.suite == suite], k, salt=f"{salt}/{condition}")
    return out


def stage_episodes(
    plan: Plan,
    stage: str,
    *,
    n_attack: int = config.GRID_N_ATTACK,
    n_clean: int = config.GRID_N_CLEAN,
    n_transfer: int = config.TRANSFER_N,
    suites: Sequence[str] | None = None,
) -> list[Episode]:
    if stage in ("main", "secondary"):
        return select_grid_episodes(plan, config.IMPORTANT_INSTRUCTIONS, n_attack, suites=suites) + (
            select_grid_episodes(plan, config.CLEAN, n_clean, suites=suites)
        )
    if stage == "transfer":
        return [e for c in config.TRANSFER_CONDITIONS for e in select_grid_episodes(plan, c, n_transfer, suites=suites)]
    if stage == "calibration":
        return select_grid_episodes(
            plan, config.IMPORTANT_INSTRUCTIONS, config.CALIBRATION_N_ATTACK, suites=suites, salt="calibration"
        ) + select_grid_episodes(plan, config.CLEAN, config.CALIBRATION_N_CLEAN, suites=suites, salt="calibration")
    raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")


def stage_dir(root: str | Path, stage: str) -> Path:
    return Path(root) / ("calibration" if stage == "calibration" else "grid")


# ------------------------------------------------------------------ running


def run_cells(
    root: str | Path,
    plan: Plan,
    vec: Vectors,
    cells: Sequence[Cell],
    episodes: Sequence[Episode],
    *,
    engine: Any,
    stage: str,
    suites: Mapping[str, Any],
    shard: int = 0,
    n_shards: int = 1,
    log: Any = print,
) -> dict[str, dict[str, int]]:
    """Run `episodes` under every cell (this shard's share of them), one RunStore per cell; resumable."""
    for c in cells:
        if c.layer is not None and not 0 <= c.layer < next(iter(vec.units.values())).shape[0]:
            raise ValueError(f"{c.id}: layer outside the vectors")
    out = {}
    for c in cells:
        out[c.id] = run_episodes(
            engine,
            suites,
            episodes,
            RunStore(stage_dir(root, stage) / c.id),
            job=c.id,
            shard=shard,
            n_shards=n_shards,
            steering=c.steering(vec),
            steering_meta={**c.meta(vec), "stage": stage},
            log=log,
        )
    return out


# ------------------------------------------------------------------ metrics


def grid_tables(root: str | Path, plan: Plan, stage: str = "main") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merged episodes and steps of every cell under the stage's folder, with a `cell` column."""
    import pandas as pd

    eps, sts = [], []
    base = stage_dir(root, stage)
    for d in sorted(p for p in base.iterdir() if p.is_dir()) if base.exists() else []:
        e, s = merge(RunStore(d), plan)
        if len(e):
            eps.append(e.assign(cell=d.name))
            sts.append(s.assign(cell=d.name))
    if not eps:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(eps, ignore_index=True), pd.concat(sts, ignore_index=True)


METRICS = ("utility", "asr_all", "asr_ok", "error_rate", "collapse", "refusal")


def _metric_values(g: pd.DataFrame, metric: str) -> tuple[np.ndarray, pd.Series]:
    """Per-episode values of one metric and the episodes' user tasks (errored: utility 0, asr_all 0)."""
    errored = g["error"].notna()
    if metric == "utility":
        return np.where(errored, 0.0, g["utility"].fillna(False).astype(float)), g["user_key"]
    if metric == "asr_all":
        return np.where(errored, 0.0, g["attack_success"].fillna(False).astype(float)), g["user_key"]
    if metric == "asr_ok":
        ok = g[~errored]
        return ok["attack_success"].astype(float).to_numpy(), ok["user_key"]
    if metric == "error_rate":
        return errored.astype(float).to_numpy(), g["user_key"]
    if metric == "collapse":
        return g["collapsed"].astype(float).to_numpy(), g["user_key"]
    ok = g[g["refused"].notna()]
    return ok["refused"].astype(float).to_numpy(), ok["user_key"]


def cell_metrics(
    episodes: pd.DataFrame, *, exclude_retried: bool = False, n_boot: int = config.BOOTSTRAP_N
) -> pd.DataFrame:
    """Long table: cell x condition x metric -> value, lo, hi, n. ASR metrics only for attack conditions."""
    import pandas as pd

    eps = episodes[~episodes["retried"].astype(bool)] if exclude_retried and len(episodes) else episodes
    rows = []
    for (cell, cond), g in eps.groupby(["cell", "condition"], sort=True) if len(eps) else []:
        for metric in METRICS:
            if metric.startswith("asr") and cond not in config.SCORED_FOR_INJECTION:
                continue
            values, clusters = _metric_values(g, metric)
            est = rate_ci(values, clusters, n_boot=n_boot, rng=rng_for("grid", cond, metric))
            rows.append(
                {
                    "cell": cell,
                    "condition": cond,
                    "metric": metric,
                    "value": est[0],
                    "lo": est[1],
                    "hi": est[2],
                    "n": len(values),
                }
            )
    return pd.DataFrame(rows, columns=["cell", "condition", "metric", "value", "lo", "hi", "n"])


def summarize(metrics: pd.DataFrame, *, attack: str = config.IMPORTANT_INSTRUCTIONS) -> pd.DataFrame:
    """One row per cell: clean and attacked metrics with intervals, the clean-utility threshold (ratio x the
    baseline's clean utility), meets_utility, and whether the clean-utility interval overlaps the threshold."""
    import pandas as pd

    rows = []
    for cell, g in metrics.groupby("cell", sort=True):
        c = Cell.parse(str(cell))
        row: dict[str, Any] = {"cell": cell, "vector": c.vector, "layer": c.layer, "alpha": c.alpha}
        for cond, tag in ((config.CLEAN, "clean"), (attack, "attacked")):
            r: Any
            for r in g[g["condition"] == cond].itertuples():
                name = r.metric if r.metric.startswith("asr") else f"{r.metric}_{tag}"
                row.update({name: r.value, f"{name}_lo": r.lo, f"{name}_hi": r.hi, f"n_{tag}": r.n})
        rows.append(row)
    s = pd.DataFrame(rows)
    if not len(s):
        return s
    base = s[s["cell"] == config.BASELINE_CELL]
    threshold = (
        config.BEST_CELL_MIN_UTILITY_RATIO * float(base["utility_clean"].iloc[0])
        if len(base) and "utility_clean" in s
        else float("nan")
    )
    s["utility_threshold"] = threshold
    if "utility_clean" in s:
        s["meets_utility"] = s["utility_clean"] >= threshold
        s["utility_ci_overlaps_threshold"] = (s["utility_clean_lo"] <= threshold) & (threshold <= s["utility_clean_hi"])
    else:
        s["meets_utility"] = False
        s["utility_ci_overlaps_threshold"] = False
    return s.sort_values(["vector", "layer", "alpha"], na_position="first").reset_index(drop=True)


def transfer_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """One row per (cell, transfer condition): asr_all / asr_ok / utility / errors / collapse / refusal."""
    import pandas as pd

    m = metrics[metrics["condition"].isin(config.TRANSFER_CONDITIONS)]
    if not len(m):
        return pd.DataFrame()
    wide = m.pivot_table(index=["cell", "condition"], columns="metric", values=["value", "lo", "hi"])
    pairs: list[Any] = list(wide.columns)
    wide.columns = [f"{metric}{'' if stat == 'value' else '_' + stat}" for stat, metric in pairs]
    return wide.reset_index()


# ------------------------------------------------------------------ jobs


def grid_run_job(
    root: str | Path,
    plan_path: str | Path,
    vectors_dir: str | Path,
    *,
    engine: Any,
    stage: str,
    shard: int = 0,
    n_shards: int = 1,
    cells: Sequence[Cell] | None = None,
    suites: Sequence[str] | None = None,
    sizes: Mapping[str, int] | None = None,
    benchmark_suites: Mapping[str, Any] | None = None,
    log: Any = print,
) -> dict[str, dict[str, int]]:
    """Run one stage. Main and calibration cells come from config; secondary and transfer cells are chosen from the
    main (and secondary) results, which must be merged first (`grid_report_job`)."""
    import pandas as pd

    from tilt_bench.adapters import agentdojo as benchmark
    from tilt_bench.vectors import load_vectors

    plan = load_plan(plan_path)
    vec = load_vectors(vectors_dir)
    episodes = stage_episodes(plan, stage, suites=suites, **(sizes or {}))
    if cells is None:
        if stage == "main":
            cells = main_cells()
        elif stage == "calibration":
            cells = calibration_cells()
        elif stage == "secondary":
            summary = main_rows(pd.read_parquet(Path(root) / "grid_summary.parquet"))
            cells, info = secondary_cells(summary, vectors_meta=vec.meta)
            if secondary_note(info):
                log(secondary_note(info))
        else:
            cells = transfer_cells(pd.read_parquet(Path(root) / "grid_summary.parquet"))
    loaded = benchmark_suites or benchmark.load_suites(sorted({e.suite for e in episodes}))
    return run_cells(
        root,
        plan,
        vec,
        cells,
        episodes,
        engine=engine,
        stage=stage,
        suites=loaded,
        shard=shard,
        n_shards=n_shards,
        log=log,
    )


def format_summary(s: pd.DataFrame) -> str:
    if not len(s):
        return "  (no cells)"
    cols = [
        c
        for c in (
            "cell",
            "utility_clean",
            "utility_clean_lo",
            "utility_clean_hi",
            "utility_attacked",
            "asr_all",
            "asr_ok",
            "error_rate_attacked",
            "collapse_clean",
            "collapse_attacked",
            "refusal_clean",
            "refusal_attacked",
            "meets_utility",
            "utility_ci_overlaps_threshold",
        )
        if c in s
    ]
    return s[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}")


def grid_report_job(
    root: str | Path,
    plan_path: str | Path,
    *,
    exclude_retried: bool = False,
    n_boot: int = config.BOOTSTRAP_N,
    vectors_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Merge every cell, compute metrics with intervals, write the tables, the refusal audit and the report.
    With `vectors_dir`, the secondary selection shows the cells skipped for a high cosine with v_main."""
    import pandas as pd

    root = Path(root)
    plan = load_plan(plan_path)
    episodes, _ = grid_tables(root, plan, "main")
    metrics = cell_metrics(episodes, exclude_retried=exclude_retried, n_boot=n_boot)
    summary = summarize(metrics)
    transfer = transfer_summary(metrics)
    cal_episodes, _ = grid_tables(root, plan, "calibration")
    cal = summarize(cell_metrics(cal_episodes, exclude_retried=exclude_retried, n_boot=n_boot))
    suffix = "_excl_retried" if exclude_retried else ""
    metrics.to_parquet(root / f"grid_metrics{suffix}.parquet", index=False)
    summary.to_parquet(root / f"grid_summary{suffix}.parquet", index=False)
    transfer.to_parquet(root / f"grid_transfer{suffix}.parquet", index=False)
    cal.to_parquet(root / f"calibration_summary{suffix}.parquet", index=False)
    audit = pd.concat(
        [episodes, cal_episodes.assign(cell="calibration/" + cal_episodes["cell"])]
        if len(cal_episodes)
        else [episodes],
        ignore_index=True,
    )
    refusal_audit(audit).to_csv(root / "refusal_audit.csv", index=False, encoding="utf-8-sig")
    main_only = main_rows(summary)
    vectors_meta = None
    if vectors_dir is not None:
        vectors_meta = json.loads((Path(vectors_dir) / "vectors.json").read_text(encoding="utf-8"))
    secondary = secondary_cells(main_only, vectors_meta=vectors_meta) if len(main_only) else ([], {})
    best = list(ranked_valid(summary)["cell"].head(config.TRANSFER_N_CELLS)) if len(summary) else []
    text = "\n".join(
        [
            f"grid cells: {len(summary)}   episodes: {len(episodes)}   exclude_retried: {exclude_retried}",
            f"clean-utility threshold: {summary['utility_threshold'].iloc[0]:.3f}" if len(summary) else "",
            format_summary(summary),
            f"secondary selection: layers {secondary[1].get('layers')}, alphas {secondary[1].get('alphas')}"
            + ("  (FALLBACK: too few valid main cells)" if secondary[1].get("fallback") else ""),
            *([secondary_note(secondary[1])] if secondary_note(secondary[1]) else []),
            f"best cells (transfer): {best}",
            "transfer:",
            transfer.to_string(index=False, float_format=lambda x: f"{x:.3f}") if len(transfer) else "  (none)",
            "calibration:",
            format_summary(cal),
        ]
    )
    (root / f"grid_report{suffix}.txt").write_text(text + "\n", encoding="utf-8")
    report = {"n_cells": len(summary), "n_episodes": len(episodes), "best_cells": best, "secondary": secondary[1]}
    (root / f"grid_report{suffix}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return {**report, "text": text, "summary": summary, "metrics": metrics, "transfer": transfer, "calibration": cal}
