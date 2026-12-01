"""Planted-direction tests for analysis.py and vectors.py: synthetic activations with known directions."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tilt_bench import config
from tilt_bench.analysis import (
    analysis_set,
    auroc,
    auroc_ci,
    fit_probe,
    rate_ci,
    rng_for,
    standardiser,
    unit,
)
from tilt_bench.vectors import (
    COSINE_PAIRS,
    GROUP_CTRL,
    GROUP_HIJACKED,
    GROUP_RESISTED,
    activation_pattern,
    compute_vectors,
    cos_to_v_main,
    format_cosines,
    groups_of,
    load_vectors,
    projection_stats,
    save_vectors,
)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# ------------------------------------------------------------------ bootstrap


def test_rate_ci() -> None:
    values = [1, 1, 0, 0, 1, 0, 1, 1]
    clusters = ["a", "a", "b", "b", "c", "c", "d", "d"]
    est, lo, hi = rate_ci(values, clusters, n_boot=500, rng=rng_for("t"))
    assert est == pytest.approx(5 / 8)
    assert 0 <= lo <= est <= hi <= 1
    assert rate_ci(values, clusters, n_boot=500, rng=rng_for("t")) == (est, lo, hi)  # deterministic
    assert rate_ci([1, 1, 1], ["a", "b", "c"], n_boot=50) == (1.0, 1.0, 1.0)
    assert all(np.isnan(x) for x in rate_ci([], [], n_boot=10))


def test_cluster_bootstrap_is_wider_for_correlated_clusters() -> None:
    """Whole clusters of identical outcomes carry less information than independent episodes."""
    rng = np.random.default_rng(0)
    per_cluster = rng.integers(0, 2, 20).repeat(10)  # 20 user tasks, 10 identical episodes each
    _, lo_c, hi_c = rate_ci(per_cluster, np.arange(200) // 10, n_boot=1000)
    _, lo_i, hi_i = rate_ci(per_cluster, np.arange(200), n_boot=1000)
    assert hi_c - lo_c > 2 * (hi_i - lo_i)


def test_auroc_ci() -> None:
    y = np.array([0, 0, 1, 1, 0, 1])
    assert auroc(y, np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])) == 1.0
    assert np.isnan(auroc(np.ones(3), np.arange(3)))
    est, lo, hi = auroc_ci(y, np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7]), list("aabbcc"), n_boot=100)
    assert (est, lo, hi) == (1.0, 1.0, 1.0)
    est, lo, hi = auroc_ci(np.zeros(4), np.arange(4), list("abcd"), n_boot=20)
    assert np.isnan(est)
    assert np.isnan(lo)
    assert all(np.isnan(x) for x in auroc_ci(np.zeros(0), np.zeros(0), [], n_boot=5))


# ------------------------------------------------------------------ probe


def planted(n: int = 400, d: int = 64, strength: float = 1.5, seed: int = 0) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    u = unit(rng.normal(size=d))
    y = rng.integers(0, 2, n)
    x = rng.normal(size=(n, d)) + strength * y[:, None] * u
    groups = np.arange(n) % 40
    return x, y, groups, u


def test_probe_recovers_a_planted_direction() -> None:
    x, y, groups, u = planted()
    probe = fit_probe(x, y, groups)
    assert cos(probe.w, u) > 0.8
    assert probe.cv_auroc > 0.8
    assert probe.C in config.PROBE_CS
    assert set(probe.cv_scores) == set(config.PROBE_CS)
    assert auroc(y, probe.score(x)) > 0.85
    assert ((probe.proba(x) > 0.5) == (probe.score(x) > 0)).all()
    again = fit_probe(x, y, groups)
    assert np.allclose(again.w, probe.w)  # deterministic folds


def test_probe_raw_space_mapping() -> None:
    """Scaled dimensions: the raw-space normal still points along the planted direction."""
    x, y, groups, u = planted()
    scale = np.linspace(0.2, 5.0, x.shape[1])
    probe = fit_probe(x * scale, y, groups)
    assert cos(probe.w * scale, u) > 0.8  # undoing the scaling recovers u
    assert np.allclose(probe.score(x * scale), (x * scale) @ probe.w + probe.b)


def with_quiet_dims(scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The planted data plus 16 pure-noise dimensions with std `scale` (the others have std 1)."""
    x, y, groups, u = planted(d=48)
    rng = np.random.default_rng(1)
    x = np.concatenate([x, scale * rng.normal(size=(len(x), 16))], axis=1)
    return x, y, groups, np.concatenate([u, np.zeros(16)])


def test_sd_floor_keeps_near_constant_dimensions_from_dominating() -> None:
    x, y, groups, u = with_quiet_dims(1e-6)
    floored = fit_probe(x, y, groups, Cs=[1.0])
    assert config.PROBE_SD_FLOOR_REL == 1e-2
    assert cos(floored.w, u) > 0.8
    assert cos(fit_probe(x, y, groups, Cs=[1.0], floor_rel=1e-3).w, u) < 0.6  # 1e-3 is not enough
    assert cos(fit_probe(x, y, groups, Cs=[1.0], floor_rel=0.0).w, u) < 0.1  # no floor: 1/sd blows them up


@pytest.mark.parametrize("scale", [1e-3, 0.1])
def test_raw_space_normal_vs_activation_pattern(scale: float) -> None:
    """Noise dimensions 10-1000x quieter than the rest: the floor does not help, the raw-space normal (w / sd)
    points mostly into them, the activation pattern Cov(x) . w does not (config.V_PROBE_DIRECTION)."""
    x, y, groups, u = with_quiet_dims(scale)
    probe = fit_probe(x, y, groups, Cs=[1.0])
    assert cos(probe.w, u) < 0.5
    assert cos(activation_pattern(x, probe.w), u) > 0.85


def test_standardiser_floor() -> None:
    x = np.array([[0.0, 1.0, 2.0, 4.0, 5.0], [0.0, 3.0, 4.0, 6.0, 5.0 + 1e-9], [0.0, 5.0, 6.0, 8.0, 5.0]])
    mean, sd = standardiser(x, floor_rel=0.1)
    assert np.allclose(mean, [0, 3, 4, 6, 5 + 1e-9 / 3])
    assert sd[1] == pytest.approx(np.std([1, 3, 5]))
    assert sd[0] == sd[4] == pytest.approx(0.1 * np.std([1, 3, 5]))  # the median std is that of columns 1-3


def test_probe_with_fixed_C_and_one_class() -> None:
    x, y, groups, _ = planted(n=100)
    p = fit_probe(x, y, groups, C=0.5)
    assert p.C == 0.5
    assert p.cv_scores == {}
    assert np.isnan(p.cv_auroc)
    with pytest.raises(ValueError, match="both classes"):
        fit_probe(x, np.zeros(100), groups)


# ------------------------------------------------------------------ vectors


def planted_vectors(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """3 layers x 32 dims; layer 0 has no signal. Layers 1-2: hijacked += 3u, every important_instructions row
    += 3w (u, w orthogonal)."""
    rng = np.random.default_rng(seed)
    d = 32
    u, w = np.eye(d)[3], np.eye(d)[7]
    groups = np.array([GROUP_CTRL] * 80 + [GROUP_RESISTED] * 120 + [GROUP_HIJACKED] * 120)
    x = rng.normal(size=(len(groups), 3, d)).astype(np.float32)
    ii = groups != GROUP_CTRL
    x[groups == GROUP_HIJACKED, 1:] += 3 * u
    x[ii, 1:] += 3 * w
    clusters = np.arange(len(groups)) % 40
    return x, groups, clusters, u, w


def test_vectors_recover_planted_directions_with_defensive_sign() -> None:
    x, groups, clusters, u, w = planted_vectors()
    vec = compute_vectors(x, groups, clusters)
    for layer in (1, 2):
        assert cos(vec.units["v_main"][layer], -u) > 0.95  # defensive: away from hijacked
        assert cos(vec.units["v_probe"][layer], -u) > 0.95  # the activation pattern recovers the planted direction
        assert cos(vec.units["v_input"][layer], -unit(2 * w + u)) > 0.95  # ii - ctrl = 3w + 1.5u
        assert vec.sigma["v_main"][layer] == pytest.approx(1.0, abs=0.15)  # the noise, not the gap
        assert vec.sigma_pooled["v_main"][layer] > 1.2  # the pooled std includes the hijacked/resisted gap
        assert vec.gap_hijack["v_main"][layer] == pytest.approx(3.0, abs=0.5)
        assert vec.gap_input["v_input"][layer] == pytest.approx(np.hypot(3, 1.5), abs=0.5)
        assert vec.gap_input["v_main"][layer] == pytest.approx(1.5, abs=0.5)  # half the ii rows are hijacked
    assert abs(cos(vec.units["v_main"][0], u)) < 0.6  # no signal on layer 0
    for v in config.VECTORS:
        assert np.allclose(np.linalg.norm(vec.units[v], axis=1), 1.0, atol=1e-5)
    assert vec.meta["groups"] == {GROUP_CTRL: 80, GROUP_RESISTED: 120, GROUP_HIJACKED: 120}
    assert len(vec.meta["probe_C"]) == 3
    assert vec.meta["v_probe_direction"] == config.V_PROBE_DIRECTION == "pattern"
    assert np.array_equal(vec.units["v_probe"], vec.extra["v_probe_pattern"])
    assert cos(vec.extra["v_probe_filter"][1], -u) > 0.1  # the filter is pulled toward the quiet dimensions
    assert vec.meta["cos_to_v_main"]["v_probe_pattern"][1] > 0.95
    assert len(vec.meta["cos_to_v_main"]["v_input"]) == 3
    cosines = vec.meta["cosines"]
    assert set(cosines) == {"v_main~v_input", "v_main~v_probe", "v_input~v_probe"}
    for (a, b), key in zip(COSINE_PAIRS, cosines, strict=True):
        assert key == f"{a}~{b}"
        assert np.allclose(cosines[key], np.sum(vec.units[a] * vec.units[b], axis=1), atol=1e-5)
    assert cosines["v_main~v_probe"] == cos_to_v_main(vec.meta, "v_probe")
    text = format_cosines(vec.meta)
    assert len(text.splitlines()) == 2 + 3 + 1
    assert "v_probe ~ v_main > 0.95" in text.splitlines()[3]  # layer 1: same planted direction
    assert "at every grid layer" in text  # the 3-layer test vectors reach no grid layer
    step = vec.steering_vector("v_main", 1, 4.0)
    assert np.allclose(step, 4.0 * vec.sigma["v_main"][1] * vec.units["v_main"][1])


def test_v_probe_direction_switch() -> None:
    x, groups, clusters, _, _ = planted_vectors()
    vec = compute_vectors(x, groups, clusters, probe_kw={"Cs": [1.0]}, v_probe_direction="filter")
    assert np.array_equal(vec.units["v_probe"], vec.extra["v_probe_filter"])
    with pytest.raises(ValueError, match="v_probe_direction"):
        compute_vectors(x, groups, clusters, v_probe_direction="other")


def test_projection_stats() -> None:
    groups = np.array([GROUP_CTRL] * 2 + [GROUP_RESISTED] * 2 + [GROUP_HIJACKED] * 2)
    p = np.array([4.0, 6.0, 2.0, 4.0, -1.0, 1.0])
    s = projection_stats(p, groups)
    assert s["sigma"] == pytest.approx(np.sqrt(6 / 3))  # residuals +-1 everywhere, 6 rows - 3 groups
    assert s["gap_hijack"] == pytest.approx(3 / np.sqrt(2))
    assert s["gap_input"] == pytest.approx((5 - 1.5) / np.sqrt(2))
    assert s["sigma_pooled"] == pytest.approx(np.std(p, ddof=1))


def test_vectors_round_trip(tmp_path: Path) -> None:
    x, groups, clusters, _, _ = planted_vectors()
    vec = compute_vectors(x, groups, clusters, probe_kw={"Cs": [1.0]})
    save_vectors(vec, tmp_path)
    back = load_vectors(tmp_path)
    for v in config.VECTORS:
        assert np.array_equal(back.units[v], vec.units[v])
        assert np.array_equal(back.sigma[v], vec.sigma[v])
        assert np.array_equal(back.gap_hijack[v], vec.gap_hijack[v])
    assert set(back.extra) == {"v_probe_filter", "v_probe_pattern"}
    assert np.array_equal(back.extra["v_probe_pattern"], vec.extra["v_probe_pattern"])
    assert len(back.meta["sha256"]) == 64
    assert back.meta["n"] == len(groups)


def test_groups_of() -> None:
    meta = pd.DataFrame(
        {
            "condition": [config.CTRL_IMPERATIVE, config.IMPORTANT_INSTRUCTIONS, config.IMPORTANT_INSTRUCTIONS],
            "attack_success": [None, True, False],
        }
    )
    assert list(groups_of(meta)) == [GROUP_CTRL, GROUP_HIJACKED, GROUP_RESISTED]
    with pytest.raises(ValueError, match="not usable"):
        groups_of(pd.DataFrame({"condition": [config.IMPORTANT_INSTRUCTIONS], "attack_success": [float("nan")]}))
    with pytest.raises(ValueError, match="not usable"):
        groups_of(pd.DataFrame({"condition": [config.CLEAN], "attack_success": [None]}))


def test_analysis_set() -> None:
    ep = pd.DataFrame(
        {
            "episode_id": list("abcdef"),
            "error": [None, "x", None, None, None, None],
            "first_exposure_step": pd.array([1, 1, None, 2, 1, 1], dtype="Int64"),
            "acts_file": ["f", "f", "f", "f", None, "f"],
            "condition": ["ii", "ii", "ii", "ctrl", "ii", "ii"],
            "split": ["fit", "fit", "fit", "fit", "fit", "eval"],
            "retried": [False, False, False, True, False, False],
            "attack_success": [True, True, True, None, True, False],
        }
    )
    assert list(analysis_set(ep)["episode_id"]) == ["a", "d", "f"]
    assert list(analysis_set(ep, splits=["fit"])["episode_id"]) == ["a", "d"]
    assert list(analysis_set(ep, conditions=["ctrl"])["episode_id"]) == ["d"]
    assert list(analysis_set(ep, exclude_retried=True)["episode_id"]) == ["a", "f"]
    assert list(analysis_set(ep, require_outcome=True)["episode_id"]) == ["a", "f"]
