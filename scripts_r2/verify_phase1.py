"""Post-run verification assertions for Phase 1 outputs (R2-C1..C3, C9..C11)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def verify(out_dir: Path, smoke: bool = False) -> None:
    exp01 = pd.read_csv(out_dir / "exp01_runs.csv")
    exp02 = pd.read_csv(out_dir / "exp02_runs.csv")
    exp03 = pd.read_csv(out_dir / "exp03_runs.csv")
    exp09_fn = pd.read_csv(out_dir / "exp09_factorial_per_function.csv")
    exp09_pl = pd.read_csv(out_dir / "exp09_factorial_pooled.csv")
    exp10 = pd.read_csv(out_dir / "exp10_diversity_trajectories.csv")

    expected = (
        (2 * 1 * 38, 2 * 1 * 16, 2 * 1 * 15, 2 * 2 * 1 * 5)
        if smoke
        else (10 * 20 * 38, 10 * 20 * 16, 10 * 30 * 15, 4 * 2 * 20 * 5)
    )

    assert len(exp01) == expected[0], f"EXP-01 count {len(exp01)} != {expected[0]}"
    assert len(exp02) == expected[1], f"EXP-02 count {len(exp02)} != {expected[1]}"
    assert len(exp03) == expected[2], f"EXP-03 count {len(exp03)} != {expected[2]}"
    n_div_trials = len(exp10[["dimension", "function", "algorithm", "seed"]].drop_duplicates())
    assert n_div_trials == expected[3], f"EXP-10 trials {n_div_trials} != {expected[3]}"

    # Zero NaNs / Infs across all numeric columns
    for name, df in (
        ("exp01", exp01), ("exp02", exp02), ("exp03", exp03),
        ("exp09_fn", exp09_fn), ("exp09_pl", exp09_pl), ("exp10", exp10),
    ):
        num = df.select_dtypes(include=[np.number]).to_numpy()
        assert np.isfinite(num).all(), f"Non-finite values found in {name}"

    # Verify shared X0 SHA-256 and exact initial_best across all arms per (function, seed)
    for name, df in (("exp01", exp01), ("exp02", exp02), ("exp03", exp03)):
        assert (df["evaluations"] == 60_000).all(), f"Incomplete FE in {name}"
        n_sha = df.groupby(["function", "seed"])["x0_sha256"].nunique()
        assert (n_sha == 1).all(), f"Mismatched X0 SHA-256 across paired arms in {name}"
        init_span = df.groupby(["function", "seed"])["initial_best"].agg(lambda x: float(np.ptp(x)))
        assert (init_span == 0.0).all(), f"Mismatched initial_best across paired arms in {name}"

    # Verify EXP-03 RandomMatchedPbest realized firing rate closely tracks WorsePbest
    for prefix in ("PSOAcc2", "HPPSO"):
        w = exp03[exp03["algorithm"] == f"{prefix}_WorsePbest"].set_index(["function", "seed"])["realized_fire_rate"]
        m = exp03[exp03["algorithm"] == f"{prefix}_RandomMatchedPbest"].set_index(["function", "seed"])["realized_fire_rate"]
        max_diff = float(np.max(np.abs(w - m)))
        mean_diff = float(np.mean(np.abs(w - m)))
        assert mean_diff < 0.01, f"{prefix} matched fire rate mean diff too high: {mean_diff}"
        print(f"EXP-03 {prefix} Worse vs RandomMatched fire rate: mean_abs_diff={mean_diff:.5f}, max_abs_diff={max_diff:.5f}")

    # Verify EXP-10 diversity bounds
    assert (exp10["common4_H"] <= np.log(4.0) + 1e-12).all()
    assert (exp10["common4_J_norm"].between(0.0, 1.0 + 1e-12)).all()
    assert (exp10["legacy_J_norm"].between(0.0, 1.0 + 1e-12)).all()

    print(
        f"ALL PHASE 1 CHECKS PASSED: EXP-01={len(exp01)}, EXP-02={len(exp02)}, "
        f"EXP-03={len(exp03)}, EXP-10_trials={n_div_trials} ({len(exp10)} rows)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results_r2/phase1")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    target = args.output / "_smoke" if args.smoke else args.output
    verify(target, smoke=args.smoke)


if __name__ == "__main__":
    main()
