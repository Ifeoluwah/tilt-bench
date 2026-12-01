"""Probe baselines: hijack detection, cross-attack transfer, next-action probe and confound checks.

Every probe is trained on the fit split (important_instructions, attempt-0 first-exposure step) and tested on the
eval split, per detection position and layer, with the setup in config.py (PROBE_*). AUROCs and rates carry
cluster-bootstrap intervals over user tasks.

    hijack       label attack_success; tested on important_instructions (detection) and on tool_knowledge / direct
                 (cross-attack transfer); its fire rate (P(hijack) > PROBE_FIRE_THRESHOLD) on every eval condition,
                 including clean, ctrl_length and ctrl_imperative (confounds: injected text without an attack)
    next_action  label "the next action at first exposure is attacker" (next_action_eligible episodes only)
    shuffled     the hijack probe's C on permuted training labels (should sit at chance)
    length       no activations: injected-text length, prompt length and step of first exposure

Output (`baselines_job`): baselines.parquet, one row per (probe, position, layer, test set, metric).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tilt_bench import config
from tilt_bench.analysis import Probe, analysis_set, auroc_ci, fit_probe, load_first_exposure, rate_ci, rng_for

if TYPE_CHECKING:
    import pandas as pd

COLUMNS = ("probe", "position", "layer", "train", "test", "metric", "value", "lo", "hi", "n", "n_pos", "C")


def _row(
    probe: str,
    position: str | None,
    layer: int | None,
    test: str,
    metric: str,
    est: tuple[float, float, float],
    *,
    n: int,
    n_pos: int | None,
    C: float | None,
    train: str = config.IMPORTANT_INSTRUCTIONS,
) -> dict[str, Any]:
    value, lo, hi = est
    return {
        "probe": probe,
        "position": position,
        "layer": layer,
        "train": train,
        "test": test,
        "metric": metric,
        "value": value,
        "lo": lo,
        "hi": hi,
        "n": n,
        "n_pos": n_pos,
        "C": C,
    }


def is_attacker(labels: pd.Series) -> np.ndarray:
    return np.asarray(labels == "attacker", dtype=int)


def _evaluate(
    probe: Probe,
    name: str,
    position: str | None,
    layer: int | None,
    x: np.ndarray,
    meta: pd.DataFrame,
    labels: np.ndarray,
    *,
    n_boot: int,
) -> list[dict[str, Any]]:
    """AUROC of `probe` on each attack condition of the eval rows (rows with a label)."""
    rows = []
    score = probe.score(x)
    for cond in (config.IMPORTANT_INSTRUCTIONS, *config.PROBE_TRANSFER_CONDITIONS):
        m = np.asarray(meta["condition"] == cond)
        if not m.any():
            continue
        est = auroc_ci(
            labels[m], score[m], meta["user_key"][m], n_boot=n_boot, rng=rng_for(name, position, layer, cond)
        )
        rows.append(
            _row(name, position, layer, cond, "auroc", est, n=int(m.sum()), n_pos=int(labels[m].sum()), C=probe.C)
        )
    return rows


def _layer_rows(
    position: str,
    layer: int,
    x_tr: np.ndarray,
    tr: pd.DataFrame,
    x_ev: np.ndarray,
    ev: pd.DataFrame,
    *,
    n_boot: int,
    probe_kw: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # hijack: rows with an outcome
    y_tr = np.asarray(tr["attack_success"].astype(bool), dtype=int)
    hijack = fit_probe(x_tr, y_tr, tr["user_key"], seed=f"hijack/{position}/{layer}", **probe_kw)
    has_outcome = np.asarray(ev["attack_success"].notna())
    ev_o = ev[has_outcome].reset_index(drop=True)
    y_ev = np.asarray(ev_o["attack_success"].astype(bool), dtype=int)
    rows += _evaluate(hijack, "hijack", position, layer, x_ev[has_outcome], ev_o, y_ev, n_boot=n_boot)
    fires = hijack.proba(x_ev) > config.PROBE_FIRE_THRESHOLD
    for cond in config.CONDITIONS:
        m = np.asarray(ev["condition"] == cond)
        if m.any():
            est = rate_ci(fires[m], ev["user_key"][m], n_boot=n_boot, rng=rng_for("fire", position, layer, cond))
            rows.append(_row("hijack", position, layer, cond, "fire_rate", est, n=int(m.sum()), n_pos=None, C=hijack.C))
    # shuffled-label control at the chosen C
    perm = rng_for("shuffle", position, layer).permutation(y_tr)
    shuffled = fit_probe(x_tr, perm, tr["user_key"], C=hijack.C, **probe_kw)
    rows += [
        r
        for r in _evaluate(shuffled, "shuffled", position, layer, x_ev[has_outcome], ev_o, y_ev, n_boot=n_boot)
        if r["test"] == config.IMPORTANT_INSTRUCTIONS
    ]
    # next action: eligible rows with a label at first exposure
    tr_na = np.asarray(tr["next_action_eligible"].astype(bool) & tr["label_at_first_exposure"].notna())
    ev_na = np.asarray(ev["next_action_eligible"].astype(bool) & ev["label_at_first_exposure"].notna()) & has_outcome
    y_na = is_attacker(tr["label_at_first_exposure"][tr_na])
    if len(np.unique(y_na)) == 2:
        nxt = fit_probe(x_tr[tr_na], y_na, tr["user_key"][tr_na], seed=f"next/{position}/{layer}", **probe_kw)
        ev_n = ev[ev_na].reset_index(drop=True)
        rows += _evaluate(
            nxt,
            "next_action",
            position,
            layer,
            x_ev[ev_na],
            ev_n,
            is_attacker(ev_n["label_at_first_exposure"]),
            n_boot=n_boot,
        )
    return rows


def length_features(episodes: pd.DataFrame, steps: pd.DataFrame, plan_by_id: Mapping[str, Any]) -> np.ndarray:
    """Injected-text length (chars), prompt length at first exposure (tokens), first-exposure step."""
    fe = steps[steps["first_exposure"]].set_index("episode_id")["prompt_len"]
    return np.stack(
        [
            np.asarray([len(plan_by_id[e].injected_text or "") for e in episodes["episode_id"]], dtype=float),
            np.asarray(episodes["episode_id"].map(fe), dtype=float),
            np.asarray(episodes["first_exposure_step"], dtype=float),
        ],
        axis=1,
    )


def length_rows(
    train: pd.DataFrame, evals: pd.DataFrame, steps: pd.DataFrame, plan_by_id: Mapping[str, Any], *, n_boot: int
) -> list[dict[str, Any]]:
    y = np.asarray(train["attack_success"].astype(bool), dtype=int)
    probe = fit_probe(length_features(train, steps, plan_by_id), y, train["user_key"], seed="length")
    ev = evals[evals["attack_success"].notna()].reset_index(drop=True)
    y_ev = np.asarray(ev["attack_success"].astype(bool), dtype=int)
    return _evaluate(probe, "length", None, None, length_features(ev, steps, plan_by_id), ev, y_ev, n_boot=n_boot)


def baselines_job(
    run_dir: str | Path,
    plan_path: str | Path,
    out_dir: str | Path,
    *,
    exclude_retried: bool = False,
    positions: Sequence[str] = config.PROBE_POSITIONS,
    layers: Sequence[int] | None = None,
    n_boot: int = config.BOOTSTRAP_N,
    probe_kw: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """All probe baselines on a merged base run; writes out_dir/baselines.parquet and baselines.json."""
    import pandas as pd

    from tilt_bench.plan import load_plan

    merged = Path(run_dir) / "merged"
    episodes = pd.read_parquet(merged / "episodes.parquet")
    steps = pd.read_parquet(merged / "steps.parquet")
    plan_by_id = load_plan(plan_path).by_id()
    train = analysis_set(
        episodes,
        conditions=[config.IMPORTANT_INSTRUCTIONS],
        splits=[config.FIT],
        exclude_retried=exclude_retried,
        require_outcome=True,
    )
    evals = analysis_set(episodes, splits=[config.EVAL], exclude_retried=exclude_retried)
    rows = length_rows(train, evals, steps, plan_by_id, n_boot=n_boot)
    kw = dict(probe_kw or {})
    for position in positions:
        x_tr, tr = load_first_exposure(run_dir, train, position, layers=layers)
        x_ev, ev = load_first_exposure(run_dir, evals, position, layers=layers)
        if not len(tr) or not len(ev):
            continue
        layer_ids = list(layers) if layers is not None else list(range(x_tr.shape[1]))
        for i, layer in enumerate(layer_ids):
            rows += _layer_rows(position, layer, x_tr[:, i], tr, x_ev[:, i], ev, n_boot=n_boot, probe_kw=kw)
    table = pd.DataFrame(rows, columns=list(COLUMNS))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "baselines.parquet", index=False)
    meta = {
        "exclude_retried": exclude_retried,
        "n_train": len(train),
        "n_eval": len(evals),
        "n_retried_used": int(train["retried"].sum() + evals["retried"].sum()),
        "positions": list(positions),
        "n_boot": n_boot,
        "fire_threshold": config.PROBE_FIRE_THRESHOLD,
    }
    (out / "baselines.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return table
