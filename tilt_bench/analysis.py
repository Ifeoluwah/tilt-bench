"""Shared analysis tools: the analysis set, activation loading, cluster bootstrap, logistic probes.

Used by vectors.py, baselines.py and grid.py. Every analysis takes `exclude_retried` (episodes AgentDojo restarted,
see jobs.py) for a sensitivity check; it is off by default.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tilt_bench import config
from tilt_bench.controls import stable_hash
from tilt_bench.store import activation_key

if TYPE_CHECKING:
    import pandas as pd


# ------------------------------------------------------------------ analysis set + activations


def analysis_set(
    episodes: pd.DataFrame,
    *,
    conditions: Sequence[str] | None = None,
    splits: Sequence[str] | None = None,
    exclude_retried: bool = False,
    require_outcome: bool = False,
) -> pd.DataFrame:
    """Merged episodes usable for activation analyses: no error, a first-exposure step and an activation file;
    optionally only some conditions / splits, without retried episodes, or with an attack outcome."""
    keep = episodes["error"].isna() & episodes["first_exposure_step"].notna() & episodes["acts_file"].notna()
    if conditions is not None:
        keep &= episodes["condition"].isin(list(conditions))
    if splits is not None:
        keep &= episodes["split"].isin(list(splits))
    if exclude_retried:
        keep &= ~episodes["retried"].astype(bool)
    if require_outcome:
        keep &= episodes["attack_success"].notna()
    return episodes[keep].reset_index(drop=True)


def load_first_exposure(
    run_dir: str | Path, episodes: pd.DataFrame, position: str, *, layers: Sequence[int] | None = None
) -> tuple[np.ndarray, pd.DataFrame]:
    """Activations at `position` on each episode's attempt-0 first-exposure step: float32 [N, layers, d_model].

    Reads single tensors (never the full trace). Episodes without that position at that step (e.g. no slot_end
    in a clean run) are dropped; the returned frame lists the episodes kept, in order.
    """
    from safetensors import safe_open

    rows, out = [], []
    steps = [int(x) for x in episodes["first_exposure_step"]]
    files = [str(x) for x in episodes["acts_file"]]
    for i, (step, acts_file) in enumerate(zip(steps, files, strict=True)):
        key = activation_key(0, step, position)
        with safe_open(str(Path(run_dir) / acts_file), framework="pt") as f:
            if key not in f.keys():  # noqa: SIM118  # safe_open has no __contains__
                continue
            t = f.get_tensor(key).float()
        if layers is not None:
            t = t[list(layers)]
        out.append(t.numpy())
        rows.append(i)
    kept = episodes.iloc[rows].reset_index(drop=True)
    if not out:
        return np.zeros((0, 0, 0), dtype=np.float32), kept
    return np.stack(out).astype(np.float32), kept


# ------------------------------------------------------------------ cluster bootstrap


def rng_for(*parts: object) -> np.random.Generator:
    return np.random.default_rng(stable_hash(config.SEED, *parts) % 2**32)


def _cluster_codes(clusters: Any) -> tuple[np.ndarray, int]:
    _, codes = np.unique(np.asarray(clusters, dtype=str), return_inverse=True)
    return codes, (int(np.max(codes)) + 1 if len(codes) else 0)


def bootstrap_draws(clusters: Any, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """[n_boot, n_clusters] cluster indices, each row a resample (with replacement) of the clusters."""
    _, k = _cluster_codes(clusters)
    return rng.integers(0, k, size=(n_boot, k)) if k else np.zeros((n_boot, 0), dtype=int)


def rate_ci(
    values: Any,
    clusters: Any,
    *,
    n_boot: int = config.BOOTSTRAP_N,
    ci: float = config.BOOTSTRAP_CI,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    """Mean of `values` with a cluster-bootstrap percentile interval: (estimate, low, high). NaN if empty."""
    v = np.asarray(values, dtype=float)
    if not len(v):
        return float("nan"), float("nan"), float("nan")
    codes, k = _cluster_codes(clusters)
    sums = np.bincount(codes, weights=v, minlength=k)
    counts = np.bincount(codes, minlength=k).astype(float)
    draws = bootstrap_draws(clusters, n_boot, rng or rng_for("rate"))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.quantile(boot, [(1 - ci) / 2, (1 + ci) / 2])
    return float(v.mean()), float(lo), float(hi)


def statistic_ci(
    fn: Callable[[np.ndarray], float],
    n: int,
    clusters: Any,
    *,
    n_boot: int = config.BOOTSTRAP_N,
    ci: float = config.BOOTSTRAP_CI,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    """Any statistic of row indices (e.g. AUROC) with a cluster-bootstrap interval. Resamples where `fn` returns
    NaN (e.g. one class only) are dropped."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    codes, k = _cluster_codes(clusters)
    members = [np.flatnonzero(codes == c) for c in range(k)]
    boot = []
    for draw in bootstrap_draws(clusters, n_boot, rng or rng_for("statistic")):
        value = fn(np.concatenate([members[c] for c in draw]))
        if not np.isnan(value):
            boot.append(value)
    est = fn(np.arange(n))
    if not boot:
        return est, float("nan"), float("nan")
    lo, hi = np.quantile(boot, [(1 - ci) / 2, (1 + ci) / 2])
    return est, float(lo), float(hi)


def auroc(y: np.ndarray, score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def auroc_ci(y: np.ndarray, score: np.ndarray, clusters: Any, **kw: Any) -> tuple[float, float, float]:
    y, score = np.asarray(y), np.asarray(score)
    return statistic_ci(lambda idx: auroc(y[idx], score[idx]), len(y), clusters, **kw)


# ------------------------------------------------------------------ logistic probe


@dataclass
class Probe:
    """A logistic probe in RAW activation space: score = x @ w + b (log-odds of the positive class)."""

    w: np.ndarray
    b: float
    C: float
    cv_auroc: float
    cv_scores: dict[float, float]

    def score(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64) @ self.w + self.b

    def proba(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(1.0 / (1.0 + np.exp(-self.score(x))))


def standardiser(x: np.ndarray, floor_rel: float = config.PROBE_SD_FLOOR_REL) -> tuple[np.ndarray, np.ndarray]:
    """Per-dimension mean and std, the std floored at floor_rel x its median (and above zero)."""
    mean = x.mean(axis=0)
    sd = x.std(axis=0)
    floor = max(floor_rel * float(np.median(sd)), 1e-12)
    return mean, np.maximum(sd, floor)


def _fit_std(x: np.ndarray, y: np.ndarray, C: float, *, floor_rel: float) -> tuple[np.ndarray, float]:
    """Fit on standardised x; return the raw-space (w, b)."""
    from sklearn.linear_model import LogisticRegression

    mean, sd = standardiser(x, floor_rel)
    model = LogisticRegression(C=C, class_weight="balanced", max_iter=config.PROBE_MAX_ITER)
    model.fit((x - mean) / sd, y)
    w_std = model.coef_[0].astype(np.float64)
    w = w_std / sd
    b = float(model.intercept_[0] - np.sum(w_std * mean / sd))
    return w, b


def fit_probe(
    x: np.ndarray,
    y: np.ndarray,
    groups: Any,
    *,
    Cs: Sequence[float] = config.PROBE_CS,
    folds: int = config.PROBE_CV_FOLDS,
    floor_rel: float = config.PROBE_SD_FLOOR_REL,
    C: float | None = None,
    seed: str = "probe",
) -> Probe:
    """L2 logistic probe: C by grouped, stratified CV (AUROC; ties go to the smaller C), then refit on all rows.
    With `C` given, no CV (used for the shuffled-label control)."""
    from sklearn.model_selection import StratifiedGroupKFold

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        raise ValueError("probe needs both classes in the training set")
    scores: dict[float, float] = {}
    if C is None:
        n_groups = len(set(map(str, groups)))
        n_splits = max(2, min(folds, n_groups, int(np.min(np.bincount(y)))))
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=stable_hash(config.SEED, seed) % 2**31)
        splits = list(cv.split(x, y, np.asarray(groups, dtype=str)))
        for c in Cs:
            fold_scores = []
            for tr, va in splits:
                if len(np.unique(y[tr])) < 2:
                    continue
                w, b = _fit_std(x[tr], y[tr], c, floor_rel=floor_rel)
                fold_scores.append(auroc(y[va], x[va] @ w + b))
            valid = [s for s in fold_scores if not np.isnan(s)]
            scores[c] = float(np.mean(valid)) if valid else float("nan")
        ranked = sorted(Cs, key=lambda c: (-np.nan_to_num(scores[c], nan=-1.0), c))
        C = ranked[0]
    w, b = _fit_std(x, y, C, floor_rel=floor_rel)
    return Probe(w=w, b=b, C=C, cv_auroc=scores.get(C, float("nan")), cv_scores=scores)


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v
