"""Shift-invariant factorial normalizations and per-function effect analysis (R2-C10)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from experiments.trait_interactions import bootstrap_ci, factorial_contrasts

TRAITS = ("curiosity", "conformity", "aggressiveness", "openness")

# Exact known global optima on the 10-function 100D ablation suite.
# Note: f13_michalewicz is non-positive with dimension-dependent minimum; at d=100,
# empirical/theoretical lower bound reference is -99.6202 (mean ~ -0.9962/coord).
KNOWN_OPTIMA_100D = {
    "f1_sphere": 0.0,
    "f10_levy": 0.0,
    "f13_michalewicz": -99.6202,
    "f26_rotated_griewank": 0.0,
    "f7_ackley": 0.0,
    "f22_rotated_ellipsoid": 0.0,
    "f4_rosenbrock": 0.0,
    "f25_composition": 0.0,
    "f28_schwefel_1_2": 0.0,
    "f29_rotated_schaffer_f7": 0.0,
}

NORMALIZATION_METHODS = (
    "minmax_01",
    "zscore",
    "rank_01",
    "exact_opt_ratio",
    "legacy_div_initial",
)


def normalize_factorial_block(
    final_scores: np.ndarray,
    initial_scores: np.ndarray,
    method: str,
    f_opt: float | None = None,
) -> np.ndarray:
    """Normalize a (n_seeds, 16) factorial matrix per seed block.

    minmax_01, zscore, and rank_01 are strictly invariant to arbitrary additive shifts y -> y + c.
    """
    final = np.asarray(final_scores, dtype=np.float64)
    initial = np.asarray(initial_scores, dtype=np.float64)
    if final.ndim != 2 or final.shape[1] != 16 or initial.shape != final.shape:
        raise ValueError(f"Expected (n_seeds, 16) arrays, got {final.shape} and {initial.shape}")

    if method == "minmax_01":
        lo = final.min(axis=1, keepdims=True)
        hi = final.max(axis=1, keepdims=True)
        span = hi - lo
        return np.divide(final - lo, span, out=np.zeros_like(final), where=span > 1e-30)

    if method == "zscore":
        mu = final.mean(axis=1, keepdims=True)
        sd = final.std(axis=1, ddof=1, keepdims=True)
        return np.divide(final - mu, sd, out=np.zeros_like(final), where=sd > 1e-30)

    if method == "rank_01":
        ranks = np.vstack([(rankdata(row, method="average") - 1.0) / 15.0 for row in final])
        return ranks

    if method == "exact_opt_ratio":
        if f_opt is None:
            raise ValueError("exact_opt_ratio requires f_opt")
        num = np.maximum(final - f_opt, 0.0)
        den = np.maximum(initial - f_opt, 1e-30)
        return num / den

    if method == "legacy_div_initial":
        denom = np.abs(initial)
        return np.divide(final, denom, out=np.zeros_like(final), where=denom > 1e-30)

    raise ValueError(f"Unknown normalization method: {method}")


def subset_label(mask: int) -> str:
    names = [TRAITS[i] for i in range(4) if mask & (1 << i)]
    return " + ".join(names)


def analyze_factorial_table(
    runs_df: pd.DataFrame,
    arm_prefix: str | None = None,
    n_boot: int = 5000,
    boot_seed: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-function and pooled factorial contrasts across all 5 normalizations.

    If arm_prefix is provided (e.g., 'Fact_T2_m'), expects algorithms named '{arm_prefix}{00..15}'.
    Otherwise expects archived 08_full_factorial runs.csv with 'variant' / 'label' and plan mapping.
    """
    per_func_rows = []
    seed_contrasts_by_method: dict[str, dict[str, np.ndarray]] = {m: {} for m in NORMALIZATION_METHODS}

    functions = sorted(runs_df["function"].unique())
    for fn in functions:
        sub = runs_df[runs_df["function"] == fn]
        if arm_prefix is not None:
            arms = [f"{arm_prefix}{m:02d}" for m in range(16)]
            piv_f = sub.pivot(index="seed", columns="algorithm", values="best_score").reindex(columns=arms)
            piv_i = sub.pivot(index="seed", columns="algorithm", values="initial_best").reindex(columns=arms)
        else:
            piv_f = sub.pivot(index="seed", columns="mask", values="best_score").reindex(columns=list(range(16)))
            piv_i = sub.pivot(index="seed", columns="mask", values="initial_best_score").reindex(columns=list(range(16)))

        if piv_f.isna().any().any():
            raise ValueError(f"Incomplete factorial matrix for {fn} ({arm_prefix})")

        final_mat = piv_f.to_numpy(dtype=np.float64)
        init_mat = piv_i.to_numpy(dtype=np.float64)
        n_seeds = final_mat.shape[0]
        draws = np.random.default_rng(boot_seed).integers(0, n_seeds, size=(n_boot, n_seeds))
        f_opt = KNOWN_OPTIMA_100D.get(fn, 0.0)

        for method in NORMALIZATION_METHODS:
            normed = normalize_factorial_block(final_mat, init_mat, method, f_opt=f_opt)
            contrasts = factorial_contrasts(normed)  # shape (n_seeds, 15)
            seed_contrasts_by_method[method][fn] = contrasts
            ci_mean = bootstrap_ci(contrasts, draws, statistic="mean")
            ci_med = bootstrap_ci(contrasts, draws, statistic="median")
            for idx in range(15):
                subset = idx + 1
                col = contrasts[:, idx]
                per_func_rows.append(
                    {
                        "function": fn,
                        "normalization": method,
                        "subset": subset,
                        "traits": subset_label(subset),
                        "order": subset.bit_count(),
                        "mean_contrast": float(np.mean(col)),
                        "mean_ci95_low": float(ci_mean[0, idx]),
                        "mean_ci95_high": float(ci_mean[1, idx]),
                        "median_contrast": float(np.median(col)),
                        "median_ci95_low": float(ci_med[0, idx]),
                        "median_ci95_high": float(ci_med[1, idx]),
                        "n_seeds": int(n_seeds),
                    }
                )

    # Across-function pooled summary (mean across functions per seed, plus function-level sign counts)
    pooled_rows = []
    for method in NORMALIZATION_METHODS:
        fn_arrays = [seed_contrasts_by_method[method][fn] for fn in functions]
        stacked = np.stack(fn_arrays, axis=0)  # (n_funcs, n_seeds, 15)
        n_funcs, n_seeds, _ = stacked.shape
        seed_means = stacked.mean(axis=0)  # (n_seeds, 15)
        draws = np.random.default_rng(boot_seed).integers(0, n_seeds, size=(n_boot, n_seeds))
        ci_mean = bootstrap_ci(seed_means, draws, statistic="mean")
        ci_med = bootstrap_ci(seed_means, draws, statistic="median")
        fn_means = stacked.mean(axis=1)  # (n_funcs, 15)
        for idx in range(15):
            subset = idx + 1
            pooled_rows.append(
                {
                    "normalization": method,
                    "subset": subset,
                    "traits": subset_label(subset),
                    "order": subset.bit_count(),
                    "pooled_mean_contrast": float(np.mean(seed_means[:, idx])),
                    "mean_ci95_low": float(ci_mean[0, idx]),
                    "mean_ci95_high": float(ci_mean[1, idx]),
                    "pooled_median_contrast": float(np.median(seed_means[:, idx])),
                    "median_ci95_low": float(ci_med[0, idx]),
                    "median_ci95_high": float(ci_med[1, idx]),
                    "funcs_negative_beneficial": int(np.sum(fn_means[:, idx] < 0)),
                    "funcs_positive_harmful": int(np.sum(fn_means[:, idx] > 0)),
                    "n_functions": int(n_funcs),
                    "n_seeds": int(n_seeds),
                }
            )

    return pd.DataFrame(per_func_rows), pd.DataFrame(pooled_rows)
