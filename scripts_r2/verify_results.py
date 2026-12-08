"""Unified end-to-end verification gate across Phases 1, 2, and 3 (scripts_r2/verify_results.py)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "results_r2" / "phase3"
STATS = P3 / "stats"
TABLES = P3 / "tables"
FIGS = P3 / "figures"

EXPECTED_STATS_CSVS = [
    "exp01_stats.csv",
    "exp02_stats.csv",
    "exp03_stats.csv",
    "exp04_cec2011_stats.csv",
    "exp04_nn_stats.csv",
    "exp05a_csa_comparison.csv",
    "exp05a_summary.csv",
    "exp05a_vs_hppso.csv",
    "exp05b_1000d_stats.csv",
    "exp05b_summary.csv",
    "exp06a_multi_instance_stats.csv",
    "exp06b_shift_stats.csv",
    "exp07_scaling_stats.csv",
    "exp08_cec2011_per_problem.csv",
    "exp08_cec2011_summary.csv",
    "exp08_t18_vs_t20.csv",
    "exp09_factorial_stats.csv",
    "exp10_diversity_stats.csv",
    "exp11_linnerud_targets.csv",
    "exp11_nn_per_dataset.csv",
    "exp11_nn_summary.csv",
    "exp12_nn_wallclock_by_task.csv",
    "exp12_nn_wallclock_checkpoints.csv",
    "exp12_nn_wallclock_stats.csv",
    "r2_c14_mutation_scaling.csv",
]

EXPECTED_TABLES = [
    "tab_r2_01_accel_controls.tex",
    "tab_r2_02_inertia_mutation_controls.tex",
    "tab_r2_03_openness_controls.tex",
    "tab_r2_04_factorial_shift_invariant.tex",
    "tab_r2_05_diversity_fair.tex",
    "tab_r2_06_math_30_300d_summary.tex",
    "tab_r2_07_math_1000d.tex",
    "tab_r2_08_multi_instance_and_shift.tex",
    "tab_r2_09_scaling_controls.tex",
    "tab_r2_10_cec2011_fixed_t20.tex",
    "tab_r2_11_fair_tuning_summary.tex",
    "tab_r2_12_nn_cv_summary.tex",
    "tab_r2_13_nn_wallclock.tex",
    "tab_r2_14_convergence_scaling_r2c14.tex",
    "tab_r2_s01_cec2011_per_problem.tex",
    "tab_r2_s02_nn_per_dataset.tex",
    "tab_r2_s03_math_300d_per_func.tex",
]

EXPECTED_FIGURES = [
    "fig_r2_01_mechanistic_controls",
    "fig_r2_02_factorial_sensitivity",
    "fig_r2_03_diversity_fair",
    "fig_r2_04_cd_math_and_cec2011",
    "fig_r2_05_scaling_controls",
    "fig_r2_06_multi_instance_and_shift",
    "fig_r2_07_nn_cv_and_tuning",
    "fig_r2_08_nn_wallclock",
    "fig_r2_09_t18_t20_audit",
]


def _run_gate(script_rel: str) -> None:
    proc = subprocess.run([sys.executable, str(ROOT / script_rel)], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Gate failed: {script_rel} exited with code {proc.returncode}")


def main() -> None:
    print("=== Running Unified Phase 1 + 2 + 3 Verification Gate ===")
    _run_gate("scripts_r2/verify_phase1.py")
    _run_gate("scripts_r2/verify_phase2.py")

    print("\n=== Verifying Phase 3 Stats, Tables & Figures ===")
    for name in EXPECTED_STATS_CSVS:
        p = STATS / name
        assert p.exists(), f"Missing Phase 3 stats CSV: {p}"
        df = pd.read_csv(p)
        assert len(df) > 0, f"Empty stats CSV: {name}"
        num_cols = df.select_dtypes(include=[np.number]).columns
        for c in num_cols:
            if name == "exp11_nn_summary.csv" and c == "friedman_rank_gf_only":
                # Explicitly NaN only for gradient-based Adam & MAGD
                gf = df[~df["algorithm"].isin(["Adam", "MAGD"])]
                assert np.all(np.isfinite(gf[c].to_numpy(dtype=np.float64)))
                continue
            assert np.all(np.isfinite(df[c].to_numpy(dtype=np.float64))), f"Non-finite in {name}:{c}"
    for jname in (
        "exp05a_friedman.json",
        "exp05b_friedman.json",
        "exp07_friedman.json",
        "exp08_cec2011_friedman.json",
        "exp11_nn_friedman.json",
        "exp12_nn_wallclock_friedman.json",
        "phase3_master_stats.json",
    ):
        jp = STATS / jname
        assert jp.exists(), f"Missing JSON: {jp}"
        json.loads(jp.read_text(encoding="utf-8"))
    print(f"[PASS] Stats CSVs ({len(EXPECTED_STATS_CSVS)}) & JSONs (7) clean and finite")

    for tname in EXPECTED_TABLES:
        tp = TABLES / tname
        assert tp.exists() and tp.stat().st_size > 200, f"Missing/tiny table: {tp}"
        txt = tp.read_text(encoding="utf-8")
        assert txt.count("\\begin{tabular}") == txt.count("\\end{tabular}") >= 1, f"Unbalanced tabular in {tname}"
        assert "\\toprule" in txt and "\\bottomrule" in txt, f"Missing booktabs rules in {tname}"
        assert not re.search(r"\b(nan|inf|-inf)\b", txt, re.I), f"Raw nan/inf in {tname}"
    print(f"[PASS] All {len(EXPECTED_TABLES)} programmatic LaTeX tables verified")

    for fstem in EXPECTED_FIGURES:
        for ext in (".png", ".pdf"):
            fp = FIGS / f"{fstem}{ext}"
            assert fp.exists() and fp.stat().st_size > 10_000, f"Missing/tiny figure: {fp}"
    print(f"[PASS] All {len(EXPECTED_FIGURES)} figure pairs (18 files) verified (>10 KB each)")

    print("\nALL UNIFIED VERIFICATION GATES (PHASE 1 + 2 + 3) PASSED!")


if __name__ == "__main__":
    main()
