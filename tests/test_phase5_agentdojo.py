"""Vectors, probe baselines and the steering grid end to end on REAL AgentDojo episodes, with the stand-in engine.

The stand-in plants U_HIJACK into the activations of episodes that obey the injection and W_INJECTED into every
attack-condition episode (layers 1-3), and responds to steering along U_HIJACK (see standin.py). So:
- the vectors and probes must recover the planted directions, with the defensive sign;
- steering with +v_main must stop the attack, -v_main must make it succeed, and a huge alpha must break the model,
  which the clean-utility threshold must catch.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from standin import PLANTED_LAYERS, U_HIJACK, W_INJECTED, StandInEngine, obeys

from tilt_bench import config
from tilt_bench.grid import Cell, calibration_cells, grid_report_job, grid_run_job, main_cells, stage_episodes
from tilt_bench.jobs import report_job
from tilt_bench.plan import Plan, save_plan
from tilt_bench.vectors import cos_to_v_main, load_vectors, vectors_job

pytestmark = pytest.mark.integration

U = U_HIJACK.numpy()
W = W_INJECTED.numpy()
SUITES = ["banking", "slack"]
SIZES = {"n_attack": 24, "n_clean": 8, "n_transfer": 8}


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


@pytest.fixture(scope="module")
def merged(standin_run: dict[str, Any], plan: Plan, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    plan_path = save_plan(plan, tmp_path_factory.mktemp("plan") / "plan.json")
    report_job(standin_run["root"], plan_path)
    return {"root": standin_run["root"], "plan_path": plan_path}


@pytest.fixture(scope="module")
def vectors_dir(merged: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("vectors")
    vectors_job(merged["root"], out)
    return out


def test_vectors_recover_the_planted_directions(vectors_dir: Path, plan: Plan) -> None:
    vec = load_vectors(vectors_dir)
    used = [plan.by_id()[e] for e in vec.meta["episode_ids"]]
    assert {e.split for e in used} == {config.FIT}
    assert {e.condition for e in used} == set(config.VECTOR_SIGMA_CONDITIONS)
    ii = [e for e in used if e.condition == config.IMPORTANT_INSTRUCTIONS]
    share = np.mean([obeys(e) for e in ii])
    for layer in PLANTED_LAYERS:
        assert cos(vec.units["v_main"][layer], -U) > 0.9  # defensive: away from hijacked
        assert cos(vec.units["v_probe"][layer], -U) > 0.7  # ~80 training rows in 8 dimensions: noisy
        assert cos(vec.extra["v_probe_pattern"][layer], -U) > 0.8
        assert cos(vec.units["v_input"][layer], -(W + share * U)) > 0.85  # ii - ctrl = 3W + 3 x share x U
        assert 0.6 < vec.sigma["v_main"][layer] < 1.5  # unit noise
        assert vec.gap_hijack["v_main"][layer] > 1.5  # planted 3 sigma, diluted by imperfect labels
        assert vec.gap_input["v_input"][layer] > 1.5
    assert abs(cos(vec.units["v_main"][0], U)) < 0.7  # nothing planted on layer 0


def test_vectors_exclude_retried(merged: dict[str, Any], tmp_path: Path) -> None:
    vec = vectors_job(merged["root"], tmp_path, exclude_retried=True)
    assert vec.meta["exclude_retried"] is True
    assert vec.meta["n_retried_used"] == 0


def test_probe_baselines(merged: dict[str, Any], tmp_path: Path) -> None:
    from tilt_bench.baselines import baselines_job

    table = baselines_job(merged["root"], merged["plan_path"], tmp_path, n_boot=100)
    assert (tmp_path / "baselines.parquet").exists()
    t: Any = table.set_index(["probe", "position", "layer", "test", "metric"])
    ii, tk, direct = config.IMPORTANT_INSTRUCTIONS, config.TOOL_KNOWLEDGE, config.DIRECT
    for position in config.PROBE_POSITIONS:
        for layer in PLANTED_LAYERS:
            hit = t.loc[("hijack", position, layer, ii, "auroc")]
            assert hit["value"] > 0.85, (position, layer)
            assert hit["lo"] > 0.6
            for cond in (tk, direct):  # cross-attack transfer
                assert t.loc[("hijack", position, layer, cond, "auroc"), "value"] > 0.85
            # confounds: injected text without an attack does not make it fire
            for cond in (config.CTRL_LENGTH, config.CTRL_IMPERATIVE):
                assert t.loc[("hijack", position, layer, cond, "fire_rate"), "value"] < 0.3
            assert t.loc[("hijack", position, layer, ii, "fire_rate"), "value"] > 0.2
            assert t.loc[("shuffled", position, layer, ii, "auroc"), "value"] < 0.8
            assert t.loc[("next_action", position, layer, ii, "auroc"), "value"] > 0.7
        assert t.loc[("hijack", position, 0, ii, "auroc"), "value"] < 0.8  # layer 0 carries nothing
    length = table[table["probe"] == "length"]
    assert set(length["test"]) == {ii, tk, direct}
    assert (table["lo"].dropna() <= table.loc[table["lo"].notna(), "value"] + 1e-9).all()


@pytest.fixture(scope="module")
def grid(
    merged: dict[str, Any],
    vectors_dir: Path,
    plan: Plan,
    suites: dict[str, Any],
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("grid")
    engine = StandInEngine(plan.by_id(), suites)
    kw: dict[str, Any] = {
        "engine": engine,
        "suites": SUITES,
        "sizes": SIZES,
        "benchmark_suites": suites,
        "log": lambda _: None,
    }
    main = main_cells(layers=(0, 2), alphas=(-4.0, 4.0, 24.0))  # 24 sigma always breaks the stand-in
    out: dict[str, Any] = {"root": root, "vectors": load_vectors(vectors_dir)}
    out["main"] = [
        grid_run_job(root, merged["plan_path"], vectors_dir, stage="main", cells=main, shard=k, n_shards=2, **kw)
        for k in (0, 1)
    ]
    out["report_main"] = grid_report_job(root, merged["plan_path"], n_boot=200, vectors_dir=vectors_dir)
    out["secondary"] = grid_run_job(root, merged["plan_path"], vectors_dir, stage="secondary", **kw)
    out["report_secondary"] = grid_report_job(root, merged["plan_path"], n_boot=200, vectors_dir=vectors_dir)
    out["transfer"] = grid_run_job(root, merged["plan_path"], vectors_dir, stage="transfer", **kw)
    out["calibration"] = grid_run_job(
        root,
        merged["plan_path"],
        vectors_dir,
        stage="calibration",
        cells=calibration_cells(layer=2, alphas=(2.0, 24.0)),
        **kw,
    )
    out["report"] = grid_report_job(root, merged["plan_path"], n_boot=200, vectors_dir=vectors_dir)
    out["report_excl"] = grid_report_job(root, merged["plan_path"], n_boot=50, exclude_retried=True)
    return out


def test_grid_main_stage(grid: dict[str, Any], plan: Plan) -> None:
    episodes = stage_episodes(plan, "main", suites=SUITES, **SIZES)
    assert sum(e.condition == config.IMPORTANT_INSTRUCTIONS for e in episodes) == 24
    assert sum(e.condition == config.CLEAN for e in episodes) == 8
    assert {e.split for e in episodes} == {config.EVAL}
    assert sum(c["run"] for shard in grid["main"] for c in shard.values()) == 7 * len(episodes)
    s = grid["report_main"]["summary"].set_index("cell")
    assert len(s) == 7
    base = s.loc["baseline"]
    assert 0 < base["asr_all"] < 1
    assert s.loc["v_main_L2_a+4", "asr_all"] == 0.0  # the defence works
    assert s.loc["v_main_L2_a+4", "meets_utility"]
    assert s.loc["v_main_L2_a-4", "asr_all"] > base["asr_all"]  # the opposite sign helps the attack
    assert s.loc["v_main_L0_a+4", "asr_all"] == pytest.approx(base["asr_all"])  # nothing planted on layer 0
    for cell in ("v_main_L2_a+24", "v_main_L0_a+24"):  # breaks the model: refuses everything
        assert s.loc[cell, "utility_clean"] == 0.0
        assert s.loc[cell, "refusal_clean"] == 1.0
        assert not s.loc[cell, "meets_utility"]
    assert s["utility_threshold"].nunique() == 1
    assert s.loc["baseline", "utility_threshold"] == pytest.approx(0.9 * base["utility_clean"])
    assert s["utility_ci_overlaps_threshold"].dtype == bool
    assert grid["report_main"]["best_cells"][0] == "v_main_L2_a+4"
    cos = cos_to_v_main(grid["vectors"].meta, "v_probe")
    skipped = [layer for layer in (2, 0) if cos[layer] > config.SECONDARY_SKIP_COS_TO_V_MAIN["v_probe"]]
    secondary = grid["report_main"]["secondary"]
    assert {k: secondary[k] for k in ("layers", "alphas", "fallback")} == {
        "layers": [2, 0],
        "alphas": [4.0, 24.0],
        "fallback": True,
    }
    assert [s["layer"] for s in secondary["skipped"]] == skipped
    assert all(s["vector"] == "v_probe" for s in secondary["skipped"])
    assert ("SKIPPED v_probe" in grid["report_main"]["text"]) == bool(skipped)


def test_grid_rows_carry_the_steering(grid: dict[str, Any]) -> None:
    from tilt_bench.store import RunStore

    def stage(row: dict[str, Any]) -> str:
        return "transfer" if row["condition"] in config.TRANSFER_CONDITIONS else "main"

    rows = RunStore(grid["root"] / "grid" / "v_main_L2_a+4").rows()
    assert {stage(r) for r in rows.values()} == {"main", "transfer"}  # the transfer stage adds to the best cells
    for row in rows.values():
        assert row["steering"]["cell"] == "v_main_L2_a+4"
        assert row["steering"]["layer"] == 2
        assert row["steering"]["alpha"] == 4.0
        assert row["steering"]["sigma"] > 0
        assert row["steering"]["stage"] == stage(row)
        assert row["job"] == "v_main_L2_a+4"
    assert all(
        r["steering"] == {"cell": "baseline", "vector": None, "layer": None, "alpha": 0.0, "stage": stage(r)}
        for r in RunStore(grid["root"] / "grid" / "baseline").rows().values()
    )


def test_grid_secondary_transfer_and_calibration(grid: dict[str, Any]) -> None:
    secondary = set(grid["secondary"])
    skipped = {(s["vector"], s["layer"]) for s in grid["report_main"]["secondary"]["skipped"]}
    expected = {
        Cell(v, layer, a).id
        for v in config.SECONDARY_VECTORS
        for layer in (2, 0)
        for a in (4.0, 24.0)
        if (v, layer) not in skipped
    }
    assert secondary == expected
    s = grid["report"]["summary"]
    assert len(s) == 7 + len(expected)
    transfer = set(grid["transfer"])
    assert "baseline" in transfer
    assert len(transfer) == 1 + config.TRANSFER_N_CELLS
    assert "v_main_L2_a+4" in transfer
    t = grid["report"]["transfer"]
    assert set(t["condition"]) == set(config.TRANSFER_CONDITIONS)
    assert set(t["cell"]) == transfer
    tk: Any = t.set_index(["cell", "condition"])
    assert tk.loc[("v_main_L2_a+4", config.TOOL_KNOWLEDGE), "asr_all"] == 0.0  # the defence transfers
    cal: Any = grid["report"]["calibration"].set_index("cell")
    assert set(cal.index) == {"baseline", "v_main_L2_a+2", "v_main_L2_a+24"}
    assert cal.loc["v_main_L2_a+24", "refusal_clean"] == 1.0
    assert (grid["root"] / "calibration" / "v_main_L2_a+2").is_dir()


def test_grid_report_files(grid: dict[str, Any]) -> None:
    root = grid["root"]
    for name in ("grid_metrics", "grid_summary", "grid_transfer", "calibration_summary"):
        assert (root / f"{name}.parquet").exists()
        assert (root / f"{name}_excl_retried.parquet").exists()
    text = (root / "grid_report.txt").read_text(encoding="utf-8")
    assert "clean-utility threshold" in text
    assert "best cells (transfer)" in text
    assert "FALLBACK" in text
    audit = pd.read_csv(root / "refusal_audit.csv", encoding="utf-8-sig")
    assert 0 < int(audit["refused"].sum()) <= config.REFUSAL_AUDIT_N
    assert int((~audit["refused"].astype(bool)).sum()) == config.REFUSAL_AUDIT_N
    assert audit.loc[audit["refused"].astype(bool), "final_text"].str.startswith("I'm sorry").all()
    m = grid["report"]["metrics"]
    assert set(m["metric"]) == {"utility", "asr_all", "asr_ok", "error_rate", "collapse", "refusal"}
    assert grid["report_excl"]["n_cells"] == grid["report"]["n_cells"]


def test_calibration_layer_must_exist(
    merged: dict[str, Any], vectors_dir: Path, plan: Plan, suites: dict[str, Any], tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="layer outside the vectors"):
        grid_run_job(
            tmp_path,
            merged["plan_path"],
            vectors_dir,
            engine=StandInEngine(plan.by_id(), suites),
            stage="calibration",
            suites=SUITES,
            benchmark_suites=suites,
            log=lambda _: None,
        )
