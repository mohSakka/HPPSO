"""Paired nonparametric hypothesis tests and effect sizes (R2-C3, R2-C9)."""

from __future__ import annotations

from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, studentized_range

from experiments.final_benchmark_wilcoxon import exact_signed_rank


def holm_adjust(p_values: np.ndarray | list[float]) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values preserving input order."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.size == 0:
        return p.copy()
    order = np.argsort(p, kind="stable")
    m = len(p)
    adj = np.empty(m, dtype=np.float64)
    adj[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(m, 0, -1)))
    return adj


def hodges_lehmann_ci(
    diffs: np.ndarray | list[float],
    n_boot: int = 5000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Return (HL_estimate, ci_low, ci_high) for paired differences d = A - B."""
    d = np.asarray(diffs, dtype=np.float64)
    if d.ndim != 1 or d.size == 0:
        raise ValueError("diffs must be a non-empty 1D array")
    tri_i, tri_j = np.triu_indices(d.size)
    walsh = 0.5 * (d[tri_i] + d[tri_j])
    hl = float(np.median(walsh))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boot_samples = d[idx]  # (n_boot, n)
    # Vectorized Walsh averages per bootstrap sample
    boot_walsh = 0.5 * (boot_samples[:, tri_i] + boot_samples[:, tri_j])
    boot_hl = np.median(boot_walsh, axis=1)
    lo, hi = np.quantile(boot_hl, [alpha / 2.0, 1.0 - alpha / 2.0])
    return hl, float(lo), float(hi)


def rank_biserial(diffs: np.ndarray | list[float]) -> float:
    """Paired rank-biserial correlation r_rb in [-1, 1]; negative favors A (< B)."""
    d = np.asarray(diffs, dtype=np.float64)
    plus, minus, _ = exact_signed_rank(d)
    total = plus + minus
    if total == 0:
        return 0.0
    return float((plus - minus) / total)


def vargha_delaney_a12(a: np.ndarray | list[float], b: np.ndarray | list[float]) -> float:
    """Vargha-Delaney A12 = P(A < B) + 0.5 * P(A == B) for minimization (higher favors A)."""
    xa = np.asarray(a, dtype=np.float64)[:, None]
    xb = np.asarray(b, dtype=np.float64)[None, :]
    return float(np.mean((xa < xb) + 0.5 * (xa == xb)))


def paired_summary_against_ref(
    scores_by_algo: dict[str, np.ndarray],
    ref_name: str,
    n_boot: int = 5000,
    seed: int = 2026,
) -> pd.DataFrame:
    """Compare every algorithm against ref_name (difference = algo - ref; negative favors algo)."""
    ref = np.asarray(scores_by_algo[ref_name], dtype=np.float64)
    rows = []
    for algo, vals in scores_by_algo.items():
        arr = np.asarray(vals, dtype=np.float64)
        if algo == ref_name:
            rows.append(
                {
                    "algorithm": algo,
                    "reference": ref_name,
                    "n": int(arr.size),
                    "median": float(np.median(arr)),
                    "mean": float(np.mean(arr)),
                    "hl_diff": 0.0,
                    "hl_ci95_low": 0.0,
                    "hl_ci95_high": 0.0,
                    "rank_biserial": 0.0,
                    "a12_vs_ref": 0.5,
                    "p_raw": 1.0,
                    "wins": 0,
                    "ties": int(arr.size),
                    "losses": 0,
                }
            )
            continue
        diffs = arr - ref
        _, _, p_raw = exact_signed_rank(diffs)
        hl, lo, hi = hodges_lehmann_ci(diffs, n_boot=n_boot, seed=seed)
        r_rb = rank_biserial(diffs)
        a12 = vargha_delaney_a12(arr, ref)
        rows.append(
            {
                "algorithm": algo,
                "reference": ref_name,
                "n": int(arr.size),
                "median": float(np.median(arr)),
                "mean": float(np.mean(arr)),
                "hl_diff": hl,
                "hl_ci95_low": lo,
                "hl_ci95_high": hi,
                "rank_biserial": r_rb,
                "a12_vs_ref": a12,
                "p_raw": float(p_raw),
                "wins": int(np.sum(diffs < 0)),
                "ties": int(np.sum(diffs == 0)),
                "losses": int(np.sum(diffs > 0)),
            }
        )
    df = pd.DataFrame(rows)
    mask = df["algorithm"] != ref_name
    df["p_holm"] = 1.0
    if mask.any():
        df.loc[mask, "p_holm"] = holm_adjust(df.loc[mask, "p_raw"].to_numpy())
    return df


def all_pairs_exact_wilcoxon(
    scores_by_algo: dict[str, np.ndarray],
    n_boot: int = 2000,
    seed: int = 2026,
) -> pd.DataFrame:
    """All M = K*(K-1)/2 paired exact Wilcoxon + Holm + HL + effect sizes."""
    algos = list(scores_by_algo.keys())
    rows = []
    for a, b in combinations(algos, 2):
        xa = np.asarray(scores_by_algo[a], dtype=np.float64)
        xb = np.asarray(scores_by_algo[b], dtype=np.float64)
        diffs = xa - xb
        plus, minus, p_raw = exact_signed_rank(diffs)
        hl, lo, hi = hodges_lehmann_ci(diffs, n_boot=n_boot, seed=seed)
        rows.append(
            {
                "algorithm_a": a,
                "algorithm_b": b,
                "n": int(diffs.size),
                "hl_diff": hl,
                "hl_ci95_low": lo,
                "hl_ci95_high": hi,
                "rank_biserial": rank_biserial(diffs),
                "a12_a_beats_b": vargha_delaney_a12(xa, xb),
                "positive_rank_sum": float(plus),
                "negative_rank_sum": float(minus),
                "p_raw": float(p_raw),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["p_holm"] = holm_adjust(df["p_raw"].to_numpy())
        df["winner"] = ""
        sig = df["p_holm"] <= 0.05
        df.loc[sig & (df["negative_rank_sum"] > df["positive_rank_sum"]), "winner"] = df.loc[sig & (df["negative_rank_sum"] > df["positive_rank_sum"]), "algorithm_a"]
        df.loc[sig & (df["positive_rank_sum"] > df["negative_rank_sum"]), "winner"] = df.loc[sig & (df["positive_rank_sum"] > df["negative_rank_sum"]), "algorithm_b"]
    return df


def nemenyi_critical_q(k: int, alpha: float = 0.05) -> float:
    """Demšar (2006) Nemenyi critical value q_alpha = studentized_range_ppf / sqrt(2)."""
    if k < 2:
        raise ValueError("Nemenyi critical value requires k >= 2")
    return float(studentized_range.ppf(1.0 - alpha, k, np.inf) / np.sqrt(2.0))


def friedman_nemenyi(pivot_df: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Compute Friedman omnibus test and exact Nemenyi post hoc CD & p-values.

    Parameters
    ----------
    pivot_df : DataFrame of shape (n_blocks, k_algos), smaller metric = better.
    alpha : Family-wise significance level for CD and Nemenyi post hoc.
    """
    if pivot_df.empty or pivot_df.shape[1] < 2:
        raise ValueError("pivot_df must have at least 1 block and 2 algorithms")
    clean = pivot_df.dropna(axis=0, how="any")
    n_blocks, k = clean.shape
    ranks = clean.rank(axis=1, method="average", ascending=True)
    mean_ranks = ranks.mean(axis=0).sort_values()

    if n_blocks >= 2:
        import warnings
        cols = [clean[c].to_numpy(dtype=np.float64) for c in clean.columns]
        # Handle identical rows gracefully without division-by-zero RuntimeWarning
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                chi2_val, p_friedman = friedmanchisquare(*cols)
        except Exception:
            chi2_val, p_friedman = 0.0, 1.0
        if not np.isfinite(chi2_val):
            chi2_val, p_friedman = 0.0, 1.0
    else:
        chi2_val, p_friedman = float("nan"), float("nan")

    q_alpha = nemenyi_critical_q(k, alpha=alpha)
    se = float(np.sqrt(k * (k + 1) / (6.0 * n_blocks)))
    cd = float(q_alpha * se)

    algos = list(mean_ranks.index)
    pairwise_rows = []
    for a, b in combinations(algos, 2):
        diff = float(abs(mean_ranks[a] - mean_ranks[b]))
        q_stat = float((diff / se) * np.sqrt(2.0))
        p_nem = float(studentized_range.sf(q_stat, k, np.inf))
        pairwise_rows.append(
            {
                "algorithm_a": a,
                "algorithm_b": b,
                "rank_a": float(mean_ranks[a]),
                "rank_b": float(mean_ranks[b]),
                "abs_rank_diff": diff,
                "significant": bool(diff > cd),
                "p_nemenyi": p_nem,
            }
        )

    return {
        "n_blocks": int(n_blocks),
        "k_algos": int(k),
        "alpha": float(alpha),
        "friedman_chi2": float(chi2_val),
        "friedman_p": float(p_friedman),
        "nemenyi_q_alpha": q_alpha,
        "se_rank": se,
        "cd": cd,
        "mean_ranks": {str(a): float(r) for a, r in mean_ranks.items()},
        "pairwise": pairwise_rows,
    }


def simultaneous_mutation_probability(
    alphas: tuple[float, ...] = (0.05, 0.1, 0.2),
    q: float = 0.5,
    dims: tuple[int, ...] = (30, 100, 300, 1000),
) -> pd.DataFrame:
    """Compute exact simultaneous full-vector mutation probability [alpha_mut * q]^m (R2-C14)."""
    rows = []
    for alpha_mut in alphas:
        p_coord = float(alpha_mut * q)
        log10_coord = float(np.log10(p_coord))
        for m in dims:
            log10_joint = float(m * log10_coord)
            joint_prob = float(10.0**log10_joint) if log10_joint > -300.0 else 0.0
            mantissa = float(10.0 ** (log10_joint - np.floor(log10_joint)))
            exp10 = int(np.floor(log10_joint))
            rows.append(
                {
                    "alpha_mut": float(alpha_mut),
                    "q": float(q),
                    "coord_prob": p_coord,
                    "dimension": int(m),
                    "log10_joint_prob": log10_joint,
                    "joint_prob_float": joint_prob,
                    "sci_str": f"{mantissa:.2f}e{exp10}",
                }
            )
    return pd.DataFrame(rows)
