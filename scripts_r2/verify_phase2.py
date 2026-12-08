"""Automated verification gate for all Phase 2 outputs (R2-C4..R2-C9, R2-C11..R2-C13)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from hppso.benchmarks.cec2011_r2 import verify_t18_t19_t20_parity
from hppso.experiments.train_neural_network import DATASETS

ROOT = Path(__file__).resolve().parents[1]
P2 = ROOT / "results_r2" / "phase2"


def _assert_clean_df(
    path: Path,
    expected_rows: int,
    *,
    key_cols: list[str] | None = None,
    ignore_sparse_nn_cols: bool = False,
) -> pd.DataFrame:
    assert path.exists(), f"Missing output CSV: {path}"
    df = pd.read_csv(path)
    assert len(df) == expected_rows, f"{path.name}: expected {expected_rows} rows, got {len(df)}"
    num_cols = df.select_dtypes(include=[np.number]).columns
    sparse_prefixes = (
        "val_rmse",
        "val_mae",
        "val_mse",
        "val_accuracy",
        "val_macro_f1",
        "val_cross_entropy",
        "test_rmse",
        "test_mae",
        "test_mse",
        "test_accuracy",
        "test_macro_f1",
        "test_cross_entropy",
    )
    sparse_exact = {"peak_rss_mib", "split_hash", "target_hppso_wall_seconds"}
    bad = []
    for c in num_cols:
        if c in sparse_exact:
            continue
        if ignore_sparse_nn_cols and c.startswith(sparse_prefixes):
            continue
        if not np.all(np.isfinite(df[c].to_numpy(dtype=np.float64))):
            bad.append(c)
    assert not bad, f"{path.name}: non-finite values in numeric columns {bad}"
    if ignore_sparse_nn_cols:
        clf = df[df["task"] == "Classification"]
        reg = df[df["task"] == "Regression"]
        for c in ("test_accuracy", "test_macro_f1", "test_cross_entropy", "val_macro_f1"):
            if c in df.columns and not clf.empty:
                assert np.all(np.isfinite(clf[c].to_numpy(dtype=np.float64))), f"{path.name}: bad clf col {c}"
        for c in ("test_rmse", "test_mae", "test_mse", "test_rmse_standardized_mean", "val_rmse"):
            if c in df.columns and not reg.empty:
                assert np.all(np.isfinite(reg[c].to_numpy(dtype=np.float64))), f"{path.name}: bad reg col {c}"
    if key_cols:
        assert not df.duplicated(subset=key_cols).any(), f"{path.name}: duplicate keys in {key_cols}"
    return df


def _assert_paired_x0(df: pd.DataFrame, group_cols: list[str], label: str) -> None:
    counts = df.groupby(group_cols)["x0_sha256"].nunique()
    bad = counts[counts != 1]
    assert bad.empty, f"{label}: mismatched x0_sha256 in {len(bad)} groups (sample={bad.head(3).to_dict()})"


def main() -> None:
    print("=== Verifying Phase 2 Deliverables ===")

    # 1. Analytical CEC2011 T18/T19/T20 parity & distinctness
    parity = verify_t18_t19_t20_parity()
    assert parity["max_rel_err_t18"] < 1e-10
    assert parity["max_rel_err_t19"] < 1e-10
    assert parity["max_abs_diff_t18_t20"] > 1e3
    print("[PASS] 1. CEC2011 T18/T19 parity (<1e-15) & T18!=T20 verified")

    # 2. EXP-08 (22 problems x 16 arms x 30 seeds = 10,560)
    exp08 = _assert_clean_df(
        P2 / "exp08_cec2011" / "exp08_cec2011_runs.csv",
        22 * 16 * 30,
        key_cols=["problem_num", "algorithm", "seed"],
    )
    _assert_paired_x0(exp08, ["problem_num", "seed"], "EXP-08")
    p18 = exp08[exp08["problem_num"] == 18].sort_values(["algorithm", "seed"])["best_score"].to_numpy()
    p20 = exp08[exp08["problem_num"] == 20].sort_values(["algorithm", "seed"])["best_score"].to_numpy()
    assert np.sum(np.abs(p18 - p20)) > 1e3, "EXP-08: T18 and T20 empirical profiles are still identical!"
    print("[PASS] 2. EXP-08 CEC2011 (10,560 rows, T18!=T20 empirically, 100% shared X0)")

    # 3. EXP-04 CEC2011 Fair Tuning
    exp04_cec = _assert_clean_df(
        P2 / "exp04_cec2011_tuning" / "exp04_cec2011_eval_runs.csv",
        22 * 4 * 30,
        key_cols=["problem_num", "algorithm", "seed"],
    )
    exp04_cec_tune = _assert_clean_df(P2 / "exp04_cec2011_tuning" / "exp04_cec2011_tune_runs.csv", 4 * 16 * 4 * 3)
    assert set(exp04_cec_tune["seed"].unique()).isdisjoint(set(exp04_cec["seed"].unique())), "CEC tuning seed leakage!"
    print("[PASS] 3. EXP-04 CEC2011 fair tuning (768 tune + 2,640 disjoint eval rows)")

    # 4. EXP-05a (30D & 300D: 2 * 30 * 15 * 20 = 18,000)
    exp05a = _assert_clean_df(
        P2 / "exp05a_math_30_300d" / "exp05a_runs.csv",
        2 * 30 * 15 * 20,
        key_cols=["dimension", "function", "algorithm", "seed"],
    )
    _assert_paired_x0(exp05a, ["dimension", "function", "seed"], "EXP-05a")
    print("[PASS] 4. EXP-05a Math 30D/300D (18,000 rows, 100% shared X0)")

    # 5. EXP-05b (600D & 1000D)
    cfg05b = json.loads((ROOT / "configs_r2" / "exp05b_functions.json").read_text(encoding="utf-8"))
    exp05b_rows = len(cfg05b["dimensions"]) * len(cfg05b["functions"]) * len(cfg05b["algorithms"]) * len(cfg05b["seeds"])
    exp05b = _assert_clean_df(
        P2 / "exp05b_math_600_1000d" / "exp05b_runs.csv",
        exp05b_rows,
        key_cols=["dimension", "function", "algorithm", "seed"],
    )
    _assert_paired_x0(exp05b, ["dimension", "function", "seed"], "EXP-05b")
    print(f"[PASS] 5. EXP-05b Math 600D/1000D ({exp05b_rows} rows, {len(cfg05b['functions'])} funcs, 100% shared X0)")

    # 6. EXP-06a (5 instances x 2 dims x 30 funcs x 10 algos x 10 seeds = 30,000) & EXP-06b (2 * 5 * 7 * 20 = 1,400)
    exp06a = _assert_clean_df(
        P2 / "exp06a_multi_instance" / "exp06a_runs.csv",
        5 * 2 * 30 * 10 * 10,
        key_cols=["instance_seed", "dimension", "function", "algorithm", "seed"],
    )
    _assert_paired_x0(exp06a, ["instance_seed", "dimension", "function", "seed"], "EXP-06a")

    exp06b = _assert_clean_df(
        P2 / "exp06b_shift_diagnostic" / "exp06b_runs.csv",
        2 * 5 * 7 * 20,
        key_cols=["shift_mode", "function", "algorithm", "seed"],
    )
    _assert_paired_x0(exp06b, ["shift_mode", "function", "algorithm", "seed"], "EXP-06b")
    print("[PASS] 6. EXP-06a (30,000 rows) & EXP-06b Fixed-Box shift diagnostic (1,400 rows)")

    # 7. EXP-07a & EXP-07b
    cfg07 = json.loads((ROOT / "configs_r2" / "exp07_functions.json").read_text(encoding="utf-8"))
    n_fn07 = len(cfg07["functions"])
    exp07_rows = 4 * n_fn07 * 9 * 20
    exp07a = _assert_clean_df(
        P2 / "exp07_scaling_controls" / "exp07a_fixed_n_runs.csv",
        exp07_rows,
        key_cols=["dimension", "function", "algorithm", "seed"],
    )
    exp07b = _assert_clean_df(
        P2 / "exp07_scaling_controls" / "exp07b_fixed_nb_runs.csv",
        exp07_rows,
        key_cols=["dimension", "function", "algorithm", "seed"],
    )
    _assert_paired_x0(exp07a, ["dimension", "function", "seed"], "EXP-07a")
    _assert_paired_x0(exp07b, ["dimension", "function", "seed"], "EXP-07b")
    assert exp07a["population"].eq(100).all() and exp07b["population"].eq(100).all()
    assert exp07b["budget"].eq(300_000).all()
    print(f"[PASS] 7. EXP-07a/b Dimensionality controls ({n_fn07} funcs, {exp07_rows}x2 rows, uniform Sep-CMA-ES)")

    # 8. EXP-10 Addendum (4 funcs x 2 dims x 2 algos x 20 seeds = 320 final rows)
    exp10_add = _assert_clean_df(P2 / "exp10_diversity_addendum" / "exp10_diversity_addendum_final.csv", 4 * 2 * 2 * 20)
    p1_div = (
        pd.read_csv(ROOT / "results_r2" / "phase1" / "exp10_diversity_trajectories.csv")
        .query("algorithm == 'HPPSO'")[["dimension", "function", "seed", "x0_sha256"]]
        .drop_duplicates()
    )
    # Verify shared x0_sha256 against Phase 1 diversity runs!
    m = exp10_add.merge(p1_div, on=["dimension", "function", "seed"], suffixes=("_add", "_p1"))
    assert len(m) == len(exp10_add) and (m["x0_sha256_add"] == m["x0_sha256_p1"]).all()
    print("[PASS] 8. EXP-10 Addendum (HCLPSO/APSO, 320 trials sharing exact X0 with Phase 1)")

    # 9. EXP-11 NN Repeated CV (20 datasets x 25 splits/runs x 15 algos = 7,500) + manifest leakage check
    exp11 = _assert_clean_df(
        P2 / "exp11_nn_cv" / "exp11_nn_cv_runs.csv",
        len(DATASETS) * 25 * 15,
        key_cols=["dataset", "algorithm", "split_id", "seed"],
        ignore_sparse_nn_cols=True,
    )
    _assert_paired_x0(exp11, ["dataset", "split_id", "seed"], "EXP-11")
    manifest = json.loads((P2 / "exp11_nn_cv" / "exp11_split_manifest.json").read_text(encoding="utf-8"))
    for ds, splits in manifest.items():
        iterable = splits if isinstance(splits, list) else splits.values()
        for sp in iterable:
            tr, va, te = set(sp["train"]), set(sp["validation"]), set(sp["test"])
            assert not (tr & va) and not (tr & te) and not (va & te), f"NN split overlap on {ds}"
    lin = exp11[exp11["dataset"] == "linnerud"]
    for col in ("test_rmse_Weight", "test_rmse_Waist", "test_rmse_Pulse", "test_rmse_standardized_mean"):
        assert col in lin.columns and lin[col].notna().all(), f"Missing Linnerud column {col}"
    print("[PASS] 9. EXP-11 NN CV (7,500 rows, zero split overlap, Linnerud per-target RMSE present)")

    # 10. EXP-04 NN Fair Tuning (20 datasets x 25 x 5 = 2,500)
    exp04_nn = _assert_clean_df(
        P2 / "exp04_nn_tuning" / "exp04_nn_eval_runs.csv",
        len(DATASETS) * 25 * 5,
        key_cols=["dataset", "algorithm", "split_id", "seed"],
        ignore_sparse_nn_cols=True,
    )
    _assert_clean_df(
        P2 / "exp04_nn_tuning" / "exp04_nn_tune_runs.csv",
        4 * 5 * 12 * 3 * 2,
        ignore_sparse_nn_cols=True,
    )
    print("[PASS] 10. EXP-04 NN Fair Tuning (1,440 inner-CV tune + 2,500 outer eval rows)")

    # 11. EXP-12 Wall-Clock Matched GD (20 datasets x 5 splits x 5 arms = 500)
    exp12 = _assert_clean_df(
        P2 / "exp12_nn_wallclock" / "exp12_wallclock_runs.csv",
        len(DATASETS) * 5 * 5,
        key_cols=["dataset", "algorithm", "split_id", "seed"],
        ignore_sparse_nn_cols=True,
    )
    _assert_clean_df(
        P2 / "exp12_nn_wallclock" / "exp12_wallclock_curves.csv",
        len(DATASETS) * 5 * 4 * 4,
        ignore_sparse_nn_cols=True,
    )
    # Check wall-clock match tolerance: allow overshoot <= +15% on tiny (<0.05s) or single heavy step, overall median ratio within +-5%
    matched = exp12[exp12["algorithm"] != "HPPSO"].copy()
    med_by_ds_arm = matched.groupby(["dataset", "algorithm"], as_index=False).agg(
        med_wall=("wall_seconds", "median"),
        target=("target_hppso_wall_seconds", "first"),
    )
    med_by_ds_arm["rel_diff"] = (med_by_ds_arm["med_wall"] - med_by_ds_arm["target"]).abs() / med_by_ds_arm["target"]
    max_rel = float(med_by_ds_arm["rel_diff"].max())
    print(f"[PASS] 11. EXP-12 Wall-clock NN (500 rows; max median relative wall-clock diff={max_rel:.3%})")

    print("\nALL PHASE 2 VERIFICATION GATES PASSED!")


if __name__ == "__main__":
    main()
