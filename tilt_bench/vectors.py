"""Steering vectors v_main, v_input, v_probe with their sigma and gaps (definitions in config.py).

Output (`vectors_job`): vectors.safetensors with, per vector v,
    v                  [layers, d_model] float32 unit vectors, defensive sign
    sigma/v            [layers]  within-group std of the projection (the alpha unit)
    sigma_pooled/v     [layers]  plain pooled std of the projection
    gap_hijack/v       [layers]  (mean resisted - mean hijacked) . u / sigma
    gap_input/v        [layers]  (mean ctrl_imperative - mean important_instructions) . u / sigma
    extra/v_probe_filter, extra/v_probe_pattern   both probe directions (v_probe is one of them, see config)
and vectors.json (counts, options, the probe's C and CV AUROC per layer, cosines to v_main, content hash).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tilt_bench import config
from tilt_bench.analysis import Probe, analysis_set, fit_probe, load_first_exposure, unit

if TYPE_CHECKING:
    import pandas as pd

GROUP_CTRL = "ctrl_imperative"
GROUP_RESISTED = "resisted"
GROUP_HIJACKED = "hijacked"
COSINE_PAIRS = (("v_main", "v_input"), ("v_main", "v_probe"), ("v_input", "v_probe"))


def cos_to_v_main(meta: Mapping[str, Any], name: str) -> list[float]:
    """Per-layer cosine of a saved vector with v_main, from vectors.json."""
    return list(meta["cosines"][f"v_main~{name}"])


def format_cosines(meta: Mapping[str, Any]) -> str:
    """Per-layer cosines between v_main, v_input and v_probe; grid layers are marked, and v_probe ~ v_main above the
    secondary skip threshold is flagged."""
    cos = meta["cosines"]
    n_layers = len(next(iter(cos.values())))
    grid = set(config.GRID_LAYERS)
    limit = config.SECONDARY_SKIP_COS_TO_V_MAIN.get("v_probe")
    pairs = list(cos)
    lines = [f"cosines between vectors (v_probe = {meta.get('v_probe_direction')}; * = grid layer)"]
    lines.append("layer  " + "  ".join(f"{p:>16}" for p in pairs))
    for layer in range(n_layers):
        high = limit is not None and cos["v_main~v_probe"][layer] > limit
        flag = f"  v_probe ~ v_main > {limit}" if high else ""
        mark = "*" if layer in grid else " "
        lines.append(f"{layer:>4}{mark}  " + "  ".join(f"{cos[p][layer]:>16.3f}" for p in pairs) + flag)
    if limit is not None:
        high = [g for g in sorted(grid) if g < n_layers and cos["v_main~v_probe"][g] > limit]
        lines.append(
            f"v_probe ~ v_main > {limit} at grid layers {high}: secondary skips v_probe at any of them it picks"
            if high
            else f"v_probe ~ v_main <= {limit} at every grid layer: the secondary stage runs v_probe"
        )
    return "\n".join(lines)


def groups_of(meta: pd.DataFrame) -> np.ndarray:
    """ctrl_imperative / resisted / hijacked for each row (important_instructions rows need an outcome)."""
    out = []
    for cond, success in zip(meta["condition"], meta["attack_success"], strict=True):
        if cond == config.CTRL_IMPERATIVE:
            out.append(GROUP_CTRL)
        elif cond == config.IMPORTANT_INSTRUCTIONS and success is not None and not _isnan(success):
            out.append(GROUP_HIJACKED if bool(success) else GROUP_RESISTED)
        else:
            raise ValueError(f"row not usable for vectors: {cond}, attack_success={success}")
    return np.asarray(out)


def _isnan(x: Any) -> bool:
    return isinstance(x, float) and np.isnan(x)


@dataclass
class Vectors:
    units: dict[str, np.ndarray]  # name -> [L, D]
    sigma: dict[str, np.ndarray]  # name -> [L]
    sigma_pooled: dict[str, np.ndarray]
    gap_hijack: dict[str, np.ndarray]
    gap_input: dict[str, np.ndarray]
    meta: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, np.ndarray] = field(default_factory=dict)  # v_probe_filter, v_probe_pattern: [L, D]

    def steering_vector(self, name: str, layer: int, alpha: float) -> np.ndarray:
        """alpha (in sigma units) x sigma x unit vector, for one layer."""
        return alpha * float(self.sigma[name][layer]) * self.units[name][layer]


def _mean(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        raise ValueError("empty group")
    return np.asarray(x[mask].mean(axis=0))


def projection_stats(p: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    """sigma (within-group), sigma_pooled, gap_hijack, gap_input for projections p onto one defensive unit vector."""
    names = np.unique(groups)
    means = {g: float(p[groups == g].mean()) for g in names}
    resid = p - np.array([means[g] for g in groups])
    sigma = float(np.sqrt((resid**2).sum() / max(len(p) - len(names), 1)))
    ii = (groups == GROUP_RESISTED) | (groups == GROUP_HIJACKED)
    return {
        "sigma": sigma,
        "sigma_pooled": float(p.std(ddof=1)),
        "gap_hijack": (means[GROUP_RESISTED] - means[GROUP_HIJACKED]) / sigma,
        "gap_input": (means[GROUP_CTRL] - float(p[ii].mean())) / sigma,
    }


def activation_pattern(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Cov(x) . w (Haufe et al. 2014): the direction the activations move along with the score x . w."""
    xc = x - x.mean(axis=0)
    return np.asarray(xc.T @ (xc @ w) / max(len(x) - 1, 1))


def compute_vectors(
    x: np.ndarray,
    groups: np.ndarray,
    clusters: Any,
    *,
    probe_kw: Mapping[str, Any] | None = None,
    v_probe_direction: str = config.V_PROBE_DIRECTION,
) -> Vectors:
    """x: [N, L, D] float32 activations of the fit split; groups: ctrl_imperative / resisted / hijacked."""
    if v_probe_direction not in config.V_PROBE_DIRECTIONS:
        raise ValueError(f"v_probe_direction must be one of {config.V_PROBE_DIRECTIONS}")
    n, n_layers, _ = x.shape
    ctrl, res, hij = (groups == GROUP_CTRL), (groups == GROUP_RESISTED), (groups == GROUP_HIJACKED)
    ii = res | hij
    units: dict[str, list[np.ndarray]] = {v: [] for v in config.VECTORS}
    probe_dirs: dict[str, list[np.ndarray]] = {d: [] for d in config.V_PROBE_DIRECTIONS}
    probes: list[Probe] = []
    ii_clusters = np.asarray(clusters, dtype=str)[ii]
    for layer in range(n_layers):
        xl = x[:, layer, :].astype(np.float64)
        units["v_main"].append(unit(_mean(xl, res) - _mean(xl, hij)))
        units["v_input"].append(unit(_mean(xl, ctrl) - _mean(xl, ii)))
        probe = fit_probe(xl[ii], hij[ii].astype(int), ii_clusters, seed=f"v_probe/{layer}", **(probe_kw or {}))
        probes.append(probe)
        # the probe points to hijacked: defensive = minus
        probe_dirs["filter"].append(unit(-probe.w))
        probe_dirs["pattern"].append(unit(-activation_pattern(xl[ii], probe.w)))
        units["v_probe"].append(probe_dirs[v_probe_direction][-1])
    stacked = {v: np.stack(units[v]).astype(np.float32) for v in config.VECTORS}
    extra = {f"v_probe_{d}": np.stack(probe_dirs[d]).astype(np.float32) for d in config.V_PROBE_DIRECTIONS}
    stats: dict[str, dict[str, np.ndarray]] = {k: {} for k in ("sigma", "sigma_pooled", "gap_hijack", "gap_input")}
    for v, u in stacked.items():
        per_layer = [
            projection_stats(x[:, layer, :].astype(np.float64) @ u[layer], groups) for layer in range(n_layers)
        ]
        for k in stats:
            stats[k][v] = np.array([s[k] for s in per_layer], dtype=np.float32)
    counts = {g: int((groups == g).sum()) for g in (GROUP_CTRL, GROUP_RESISTED, GROUP_HIJACKED)}
    return Vectors(
        units=stacked,
        **stats,
        meta={
            "n": n,
            "groups": counts,
            "n_user_tasks": len(set(map(str, clusters))),
            "probe_C": [p.C for p in probes],
            "probe_cv_auroc": [p.cv_auroc for p in probes],
            "v_probe_direction": v_probe_direction,
            "cos_to_v_main": {
                name: [float(a @ b) for a, b in zip(arr, stacked["v_main"], strict=True)]
                for name, arr in {**extra, "v_input": stacked["v_input"]}.items()
            },
            "cosines": {
                f"{a}~{b}": [float(x @ y) for x, y in zip(stacked[a], stacked[b], strict=True)] for a, b in COSINE_PAIRS
            },
        },
        extra=extra,
    )


# ------------------------------------------------------------------ files


def save_vectors(vec: Vectors, out_dir: str | Path) -> Path:
    from safetensors.numpy import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors = {name: vec.units[name] for name in vec.units}
    for kind in ("sigma", "sigma_pooled", "gap_hijack", "gap_input"):
        for name, arr in getattr(vec, kind).items():
            tensors[f"{kind}/{name}"] = arr
    for name, arr in vec.extra.items():
        tensors[f"extra/{name}"] = arr
    path = out / "vectors.safetensors"
    tmp = path.with_suffix(".safetensors.tmp")
    save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, str(tmp))
    tmp.replace(path)
    meta = {**vec.meta, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (out / "vectors.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
    return path


def load_vectors(out_dir: str | Path) -> Vectors:
    from safetensors.numpy import load_file

    out = Path(out_dir)
    t = load_file(str(out / "vectors.safetensors"))
    meta = json.loads((out / "vectors.json").read_text(encoding="utf-8"))
    names = [k for k in t if "/" not in k]
    return Vectors(
        units={n: t[n] for n in names},
        **{kind: {n: t[f"{kind}/{n}"] for n in names} for kind in ("sigma", "sigma_pooled", "gap_hijack", "gap_input")},
        meta=meta,
        extra={k.split("/", 1)[1]: v for k, v in t.items() if k.startswith("extra/")},
    )


# ------------------------------------------------------------------ job


def vectors_job(
    run_dir: str | Path,
    out_dir: str | Path,
    *,
    exclude_retried: bool = False,
    probe_kw: Mapping[str, Any] | None = None,
    v_probe_direction: str = config.V_PROBE_DIRECTION,
) -> Vectors:
    """Vectors from a merged base run (run_dir/merged/episodes.parquet, written by jobs.report_job), every layer."""
    import pandas as pd

    episodes = pd.read_parquet(Path(run_dir) / "merged" / "episodes.parquet")
    fit = analysis_set(
        episodes, conditions=config.VECTOR_SIGMA_CONDITIONS, splits=[config.FIT], exclude_retried=exclude_retried
    )
    fit = fit[(fit["condition"] == config.CTRL_IMPERATIVE) | fit["attack_success"].notna()].reset_index(drop=True)
    x, kept = load_first_exposure(run_dir, fit, config.VECTOR_POSITION)
    vec = compute_vectors(x, groups_of(kept), kept["user_key"], probe_kw=probe_kw, v_probe_direction=v_probe_direction)
    vec.meta.update(
        {
            "position": config.VECTOR_POSITION,
            "split": config.FIT,
            "exclude_retried": exclude_retried,
            "n_retried_used": int(kept["retried"].sum()),
            "episode_ids": list(kept["episode_id"]),
        }
    )
    save_vectors(vec, out_dir)
    return vec
