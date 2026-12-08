"""Unified Phase 3 statistical analysis pipeline for Major Revision (R2-C1..R2-C14)."""

from __future__ import annotations

import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from experiments.final_benchmark_wilcoxon import exact_signed_rank  # noqa: E402
from hppso.utils.stats_r2 import (  # noqa: E402
    friedman_nemenyi,
    hodges_lehmann_ci,
    holm_adjust,
    paired_summary_against_ref,
    rank_biserial,
    simultaneous_mutation_probability,
    vargha_delaney_a12,
)

P1 = ROOT / "results_r2" / "phase1"
P2 = ROOT / "results_r2" / "phase2"
OUT = ROOT / "results_r2" / "phase3" / "stats"


def _aggregate_phase1_paired(paired_csv: Path, runs_csv: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(paired_csv)
    rows = []
    for (grp, ref, algo), sub in df.groupby(["comparison_group", "reference", "algorithm"], sort=False):
        non_ref = algo != ref
        sig = sub["p_holm"] <= 0.05
        # hl_diff = algo - ref (negative favors algo in minimization)
        wins_holm = int(((sub["hl_diff"] < 0) & sig).sum()) if non_ref else 0
        losses_holm = int(((sub["hl_diff"] > 0) & sig).sum()) if non_ref else 0
        ties_holm = int(len(sub) - wins_holm - losses_holm) if non_ref else int(len(sub))
        rec = {
            "comparison_group": grp,
            "reference": ref,
            "algorithm": algo,
            "n_functions": int(len(sub)),
            "n_per_fn": int(sub["n"].iloc[0]),
            "wins_holm": wins_holm,
            "ties_holm": ties_holm,
            "losses_holm": losses_holm,
            "median_score_across_fn": float(sub["median"].median()),
            "median_hl_diff": float(sub["hl_diff"].median()),
            "median_hl_ci_low": float(sub["hl_ci95_low"].median()),
            "median_hl_ci_high": float(sub["hl_ci95_high"].median()),
            "median_r_rb": float(sub["rank_biserial"].median()),
            "median_a12": float(sub["a12_vs_ref"].median()),
            "median_p_holm": float(sub["p_holm"].median()),
        }
        if runs_csv is not None and runs_csv.exists():
            # Filled cleanly below if needed
            pass
        rows.append(rec)
    out = pd.DataFrame(rows)
    if runs_csv is not None and runs_csv.exists():
        runs = pd.read_csv(runs_csv)
        if "realized_fire_rate" in runs.columns:
            fr = runs.groupby("algorithm", as_index=False)["realized_fire_rate"].mean().rename(
                columns={"realized_fire_rate": "mean_realized_fire_rate"}
            )
            out = out.merge(fr, on="algorithm", how="left")
    return out


def _summarize_runs_vs_ref(
    df: pd.DataFrame,
    block_cols: list[str],
    seed_col: str,
    score_col: str,
    ref_algo: str,
    n_boot: int = 2000,
    compute_all_pairs_holm: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run exact paired Wilcoxon + Holm + HL + CI + r_rb + A12 per block vs ref_algo."""
    per_block_rows = []
    algos_all = list(df["algorithm"].unique())
    for key, grp in df.groupby(block_cols, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        piv = grp.pivot(index=seed_col, columns="algorithm", values=score_col).sort_index()
        scores = {col: piv[col].to_numpy(dtype=np.float64) for col in piv.columns}
        vs_ref = paired_summary_against_ref(scores, ref_algo, n_boot=n_boot, seed=2026)

        if compute_all_pairs_holm and len(piv.columns) >= 2:
            pair_list = list(combinations(list(piv.columns), 2))
            p_raw_all = []
            for a, b in pair_list:
                _, _, pr = exact_signed_rank(scores[a] - scores[b])
                p_raw_all.append(float(pr))
            p_holm_all = holm_adjust(p_raw_all)
            all_pair_map = {}
            for (a, b), ph in zip(pair_list, p_holm_all):
                all_pair_map[(a, b)] = float(ph)
                all_pair_map[(b, a)] = float(ph)
            vs_ref["p_holm_all_pairs"] = [
                1.0 if r_algo == ref_algo else all_pair_map[(r_algo, ref_algo)]
                for r_algo in vs_ref["algorithm"]
            ]
        else:
            vs_ref["p_holm_all_pairs"] = vs_ref["p_holm"]

        for c_name, c_val in zip(block_cols, key):
            vs_ref[c_name] = c_val
        per_block_rows.append(vs_ref)

    per_block = pd.concat(per_block_rows, ignore_index=True)

    summary_rows = []
    # Aggregate across blocks
    agg_group_cols = [c for c in block_cols if c in ("dimension", "task", "shift_mode")]
    for g_key, sub_g in (per_block.groupby(agg_group_cols, sort=False) if agg_group_cols else [((), per_block)]):
        if not isinstance(g_key, tuple):
            g_key = (g_key,)
        for algo, sub in sub_g.groupby("algorithm", sort=False):
            non_ref = algo != ref_algo
            sig_ref = sub["p_holm"] <= 0.05
            sig_all = sub["p_holm_all_pairs"] <= 0.05
            w_ref = int(((sub["hl_diff"] < 0) & sig_ref).sum()) if non_ref else 0
            l_ref = int(((sub["hl_diff"] > 0) & sig_ref).sum()) if non_ref else 0
            t_ref = int(len(sub) - w_ref - l_ref) if non_ref else int(len(sub))
            w_all = int(((sub["hl_diff"] < 0) & sig_all).sum()) if non_ref else 0
            l_all = int(((sub["hl_diff"] > 0) & sig_all).sum()) if non_ref else 0
            t_all = int(len(sub) - w_all - l_all) if non_ref else int(len(sub))
            rec = {c: v for c, v in zip(agg_group_cols, g_key)}
            rec.update(
                {
                    "algorithm": algo,
                    "reference": ref_algo,
                    "n_blocks": int(len(sub)),
                    "median_hl_diff": float(sub["hl_diff"].median()),
                    "median_hl_ci_low": float(sub["hl_ci95_low"].median()),
                    "median_hl_ci_high": float(sub["hl_ci95_high"].median()),
                    "median_r_rb": float(sub["rank_biserial"].median()),
                    "median_a12": float(sub["a12_vs_ref"].median()),
                    "wins_holm_ref": w_ref,
                    "ties_holm_ref": t_ref,
                    "losses_holm_ref": l_ref,
                    "wins_holm_all": w_all,
                    "ties_holm_all": t_all,
                    "losses_holm_all": l_all,
                }
            )
            summary_rows.append(rec)
    summary = pd.DataFrame(summary_rows)
    return summary, per_block


def run_phase1_stats(master: dict) -> None:
    print("1/7 Analyzing Phase 1 mechanistic controls, factorial & diversity...")
    s1 = _aggregate_phase1_paired(P1 / "exp01_paired.csv", P1 / "exp01_runs.csv")
    s1.to_csv(OUT / "exp01_stats.csv", index=False)

    s2 = _aggregate_phase1_paired(P1 / "exp02_paired.csv", P1 / "exp02_runs.csv")
    s2.to_csv(OUT / "exp02_stats.csv", index=False)

    s3 = _aggregate_phase1_paired(P1 / "exp03_paired.csv", P1 / "exp03_runs.csv")
    s3.to_csv(OUT / "exp03_stats.csv", index=False)

    f9_pool = pd.read_csv(P1 / "exp09_factorial_pooled.csv")
    f9_pool.to_csv(OUT / "exp09_factorial_stats.csv", index=False)

    # Combined EXP-10 diversity (Phase 1 + Phase 2 Addendum)
    p1_traj = pd.read_csv(P1 / "exp10_diversity_trajectories.csv")
    p2_final = pd.read_csv(P2 / "exp10_diversity_addendum" / "exp10_diversity_addendum_final.csv")
    p1_last = (
        p1_traj.sort_values("evaluations")
        .groupby(["dimension", "function", "algorithm", "seed"], as_index=False)
        .last()
    )
    common_cols = [
        "dimension",
        "function",
        "algorithm",
        "seed",
        "evaluations",
        "best_score",
        "x0_sha256",
        "dispersion",
        "pairwise_dist",
        "step_dist",
        "common4_H",
        "common4_GS",
        "common4_J_norm",
        "common4_GS_norm",
    ]
    comb_last = pd.concat([p1_last[common_cols], p2_final[common_cols]], ignore_index=True)
    # Pairwise comparisons against HPPSO on common4_J_norm and best_score
    div_rows = []
    for (dim, fn), grp in comb_last.groupby(["dimension", "function"], sort=False):
        algos = sorted(grp["algorithm"].unique())
        piv_score = grp.pivot(index="seed", columns="algorithm", values="best_score").sort_index()
        piv_j = grp.pivot(index="seed", columns="algorithm", values="common4_J_norm").sort_index()
        piv_gs = grp.pivot(index="seed", columns="algorithm", values="common4_GS_norm").sort_index()
        piv_disp = grp.pivot(index="seed", columns="algorithm", values="dispersion").sort_index()
        piv_step = grp.pivot(index="seed", columns="algorithm", values="step_dist").sort_index()
        p_j_raw = []
        meta = []
        for a in algos:
            d_j = piv_j[a].to_numpy() - piv_j["HPPSO"].to_numpy()
            if a == "HPPSO":
                pj = 1.0
                hl_j, lo_j, hi_j = 0.0, 0.0, 0.0
            else:
                _, _, pj = exact_signed_rank(d_j)
                hl_j, lo_j, hi_j = hodges_lehmann_ci(d_j, n_boot=1500, seed=2026)
            p_j_raw.append(float(pj))
            meta.append((a, hl_j, lo_j, hi_j))
        non_ref_idx = [i for i, m in enumerate(meta) if m[0] != "HPPSO"]
        p_adj = holm_adjust([p_j_raw[i] for i in non_ref_idx])
        adj_map = {meta[i][0]: float(p) for i, p in zip(non_ref_idx, p_adj)}
        adj_map["HPPSO"] = 1.0
        for a, hl_j, lo_j, hi_j in meta:
            div_rows.append(
                {
                    "dimension": int(dim),
                    "function": fn,
                    "algorithm": a,
                    "median_score": float(np.median(piv_score[a])),
                    "median_common4_J_norm": float(np.median(piv_j[a])),
                    "median_common4_GS_norm": float(np.median(piv_gs[a])),
                    "median_dispersion": float(np.median(piv_disp[a])),
                    "median_step_dist": float(np.median(piv_step[a])),
                    "hl_diff_J_vs_HPPSO": float(hl_j),
                    "hl_ci_low_J": float(lo_j),
                    "hl_ci_high_J": float(hi_j),
                    "p_holm_J_vs_HPPSO": adj_map[a],
                }
            )
    div_df = pd.DataFrame(div_rows)
    div_df.to_csv(OUT / "exp10_diversity_stats.csv", index=False)
    master["exp10_summary"] = (
        div_df.groupby(["dimension", "algorithm"], as_index=False)[
            ["median_common4_J_norm", "median_common4_GS_norm", "median_dispersion", "median_step_dist"]
        ]
        .median()
        .to_dict("records")
    )


def run_exp05a_stats(master: dict) -> None:
    print("2/7 Analyzing EXP-05a Math 30D & 300D (K=15, 30 funcs)...")
    df = pd.read_csv(P2 / "exp05a_math_30_300d" / "exp05a_runs.csv")
    summary, per_fn = _summarize_runs_vs_ref(
        df,
        block_cols=["dimension", "function"],
        seed_col="seed",
        score_col="best_score",
        ref_algo="HPPSO",
        n_boot=2000,
        compute_all_pairs_holm=True,
    )
    friedman_out = {}
    rank_frames = []
    for dim, sub in df.groupby("dimension", sort=True):
        piv_med = sub.groupby(["function", "algorithm"], as_index=False)["best_score"].median().pivot(
            index="function", columns="algorithm", values="best_score"
        )
        piv_mean = sub.groupby(["function", "algorithm"], as_index=False)["best_score"].mean().pivot(
            index="function", columns="algorithm", values="best_score"
        )
        fn_med = friedman_nemenyi(piv_med, alpha=0.05)
        fn_mean = friedman_nemenyi(piv_mean, alpha=0.05)
        friedman_out[f"{int(dim)}d"] = {"median_based": fn_med, "mean_based": fn_mean}
        for algo, mr in fn_med["mean_ranks"].items():
            rank_frames.append(
                {
                    "dimension": int(dim),
                    "algorithm": algo,
                    "friedman_rank_median": float(mr),
                    "friedman_rank_mean": float(fn_mean["mean_ranks"][algo]),
                }
            )
    ranks_df = pd.DataFrame(rank_frames)
    summary = summary.merge(ranks_df, on=["dimension", "algorithm"], how="left").sort_values(
        ["dimension", "friedman_rank_median"]
    )
    summary.to_csv(OUT / "exp05a_summary.csv", index=False)
    per_fn.to_csv(OUT / "exp05a_vs_hppso.csv", index=False)
    (OUT / "exp05a_friedman.json").write_text(json.dumps(friedman_out, indent=2), encoding="utf-8")

    # Direct CSA-Orig vs CSA-Mod comparison across 30 functions x 2 dims
    csa = df[df["algorithm"].isin(["CSA-Orig", "CSA-Mod"])]
    _, csa_per = _summarize_runs_vs_ref(
        csa,
        block_cols=["dimension", "function"],
        seed_col="seed",
        score_col="best_score",
        ref_algo="CSA-Mod",
        n_boot=1500,
        compute_all_pairs_holm=False,
    )
    csa_per[csa_per["algorithm"] == "CSA-Orig"].to_csv(OUT / "exp05a_csa_comparison.csv", index=False)
    master["exp05a_cd_30d"] = friedman_out["30d"]["median_based"]["cd"]
    master["exp05a_cd_300d"] = friedman_out["300d"]["median_based"]["cd"]


def run_exp05b_stats(master: dict) -> None:
    print("3/7 Analyzing EXP-05b Math 1000D (K=8, 4 landscape classes)...")
    df = pd.read_csv(P2 / "exp05b_math_600_1000d" / "exp05b_runs.csv")
    summary, per_fn = _summarize_runs_vs_ref(
        df,
        block_cols=["dimension", "function"],
        seed_col="seed",
        score_col="best_score",
        ref_algo="HPPSO",
        n_boot=2000,
        compute_all_pairs_holm=True,
    )
    piv_med = df.groupby(["function", "algorithm"], as_index=False)["best_score"].median().pivot(
        index="function", columns="algorithm", values="best_score"
    )
    piv_mean = df.groupby(["function", "algorithm"], as_index=False)["best_score"].mean().pivot(
        index="function", columns="algorithm", values="best_score"
    )
    fn_med = friedman_nemenyi(piv_med, alpha=0.05)
    fn_mean = friedman_nemenyi(piv_mean, alpha=0.05)
    ranks_df = pd.DataFrame(
        [
            {
                "algorithm": a,
                "friedman_rank_median": float(r),
                "friedman_rank_mean": float(fn_mean["mean_ranks"][a]),
            }
            for a, r in fn_med["mean_ranks"].items()
        ]
    )
    per_fn = per_fn.merge(ranks_df, on="algorithm", how="left")
    per_fn.to_csv(OUT / "exp05b_1000d_stats.csv", index=False)
    summary.merge(ranks_df, on="algorithm", how="left").sort_values("friedman_rank_median").to_csv(
        OUT / "exp05b_summary.csv", index=False
    )
    (OUT / "exp05b_friedman.json").write_text(
        json.dumps({"1000d": {"median_based": fn_med, "mean_based": fn_mean}}, indent=2), encoding="utf-8"
    )
    master["exp05b_ranks"] = fn_med["mean_ranks"]


def run_exp06_and_exp07_stats(master: dict) -> None:
    print("4/7 Analyzing EXP-06a/b and EXP-07a/b scaling controls...")
    e6a = pd.read_csv(P2 / "exp06a_multi_instance" / "exp06a_runs.csv")
    med6a = e6a.groupby(["instance_seed", "dimension", "function", "algorithm"], as_index=False)["best_score"].median()
    med6a["rank"] = med6a.groupby(["instance_seed", "dimension", "function"])["best_score"].rank(
        method="average", ascending=True
    )
    inst_ranks = med6a.groupby(["dimension", "instance_seed", "algorithm"], as_index=False)["rank"].mean()
    s6a = (
        inst_ranks.groupby(["dimension", "algorithm"], as_index=False)["rank"]
        .agg(rank_mean="mean", rank_sd="std", rank_min="min", rank_max="max")
        .sort_values(["dimension", "rank_mean"])
    )
    # Also compute per-(dimension, function) mean across 50 pooled runs
    s6a.to_csv(OUT / "exp06a_multi_instance_stats.csv", index=False)

    e6b = pd.read_csv(P2 / "exp06b_shift_diagnostic" / "exp06b_runs.csv")
    s6b, _ = _summarize_runs_vs_ref(
        e6b,
        block_cols=["shift_mode", "function"],
        seed_col="seed",
        score_col="best_score",
        ref_algo="HPPSO",
        n_boot=2000,
        compute_all_pairs_holm=False,
    )
    med6b = (
        e6b.groupby(["shift_mode", "algorithm"], as_index=False)["best_score"]
        .median()
        .rename(columns={"best_score": "median_across_5funcs"})
    )
    s6b = s6b.merge(med6b, on=["shift_mode", "algorithm"], how="left")
    s6b.to_csv(OUT / "exp06b_shift_stats.csv", index=False)

    e7_rows = []
    fried7 = {}
    for regime, path in (
        ("EXP-07a_FixedN100_LinearB", P2 / "exp07_scaling_controls" / "exp07a_fixed_n_runs.csv"),
        ("EXP-07b_FixedN100_FixedB300k", P2 / "exp07_scaling_controls" / "exp07b_fixed_nb_runs.csv"),
    ):
        df7 = pd.read_csv(path)
        fried7[regime] = {}
        for dim, sub in df7.groupby("dimension", sort=True):
            piv_med = sub.groupby(["function", "algorithm"], as_index=False)["best_score"].median().pivot(
                index="function", columns="algorithm", values="best_score"
            )
            fn_res = friedman_nemenyi(piv_med, alpha=0.05)
            fried7[regime][f"{int(dim)}d"] = fn_res
            _, per_fn7 = _summarize_runs_vs_ref(
                sub,
                block_cols=["function"],
                seed_col="seed",
                score_col="best_score",
                ref_algo="HPPSO",
                n_boot=1500,
                compute_all_pairs_holm=False,
            )
            agg7 = per_fn7.groupby("algorithm", as_index=False).agg(
                median_a12_vs_hppso=("a12_vs_ref", "median"),
                wins_holm=("p_holm", lambda s: 0),  # overwritten cleanly below
            )
            w_list, t_list, l_list = [], [], []
            for algo in agg7["algorithm"]:
                sa = per_fn7[per_fn7["algorithm"] == algo]
                if algo == "HPPSO":
                    w_list.append(0)
                    t_list.append(len(sa))
                    l_list.append(0)
                else:
                    sig = sa["p_holm"] <= 0.05
                    w = int(((sa["hl_diff"] < 0) & sig).sum())
                    lo = int(((sa["hl_diff"] > 0) & sig).sum())
                    w_list.append(w)
                    t_list.append(len(sa) - w - lo)
                    l_list.append(lo)
            agg7["wins_holm"] = w_list
            agg7["ties_holm"] = t_list
            agg7["losses_holm"] = l_list
            for _, r in agg7.iterrows():
                a = r["algorithm"]
                e7_rows.append(
                    {
                        "regime": regime,
                        "dimension": int(dim),
                        "algorithm": a,
                        "friedman_rank": float(fn_res["mean_ranks"][a]),
                        "cd_05": float(fn_res["cd"]),
                        "median_a12_vs_hppso": float(r["median_a12_vs_hppso"]),
                        "wins_holm_vs_hppso": int(r["wins_holm"]),
                        "ties_holm_vs_hppso": int(r["ties_holm"]),
                        "losses_holm_vs_hppso": int(r["losses_holm"]),
                    }
                )
    e7_df = pd.DataFrame(e7_rows)
    # Spearman trend of rank vs log(dim)
    trend_rows = []
    for (regime, algo), grp in e7_df.groupby(["regime", "algorithm"], sort=False):
        rho, p_sp = spearmanr(grp["dimension"], grp["friedman_rank"])
        trend_rows.append(
            {
                "regime": regime,
                "algorithm": algo,
                "spearman_rho_rank_vs_dim": float(rho) if np.isfinite(rho) else 0.0,
                "spearman_p": float(p_sp) if np.isfinite(p_sp) else 1.0,
            }
        )
    e7_df = e7_df.merge(pd.DataFrame(trend_rows), on=["regime", "algorithm"], how="left")
    e7_df.to_csv(OUT / "exp07_scaling_stats.csv", index=False)
    (OUT / "exp07_friedman.json").write_text(json.dumps(fried7, indent=2), encoding="utf-8")
    master["exp07_hppso_ranks"] = e7_df[e7_df["algorithm"] == "HPPSO"][
        ["regime", "dimension", "friedman_rank", "cd_05"]
    ].to_dict("records")


def run_exp08_cec2011_stats(master: dict) -> None:
    print("5/7 Analyzing EXP-08 CEC2011 Fixed-T20 (K=16, N=30) & EXP-04 CEC tuning...")
    e8 = pd.read_csv(P2 / "exp08_cec2011" / "exp08_cec2011_runs.csv")
    sum_hppso, per_prob = _summarize_runs_vs_ref(
        e8,
        block_cols=["problem_num"],
        seed_col="seed",
        score_col="best_score",
        ref_algo="HPPSO",
        n_boot=2000,
        compute_all_pairs_holm=True,
    )
    sum_def, _ = _summarize_runs_vs_ref(
        e8,
        block_cols=["problem_num"],
        seed_col="seed",
        score_col="best_score",
        ref_algo="HPPSO-Default",
        n_boot=1500,
        compute_all_pairs_holm=False,
    )
    piv_med = e8.groupby(["problem_num", "algorithm"], as_index=False)["best_score"].median().pivot(
        index="problem_num", columns="algorithm", values="best_score"
    )
    piv_mean = e8.groupby(["problem_num", "algorithm"], as_index=False)["best_score"].mean().pivot(
        index="problem_num", columns="algorithm", values="best_score"
    )
    fn_med = friedman_nemenyi(piv_med, alpha=0.05)
    fn_mean = friedman_nemenyi(piv_mean, alpha=0.05)
    ranks_df = pd.DataFrame(
        [
            {
                "algorithm": a,
                "friedman_rank_median": float(r),
                "friedman_rank_mean": float(fn_mean["mean_ranks"][a]),
            }
            for a, r in fn_med["mean_ranks"].items()
        ]
    )
    sum_def_ren = sum_def[
        ["algorithm", "wins_holm_ref", "ties_holm_ref", "losses_holm_ref", "median_a12", "median_hl_diff"]
    ].rename(
        columns={
            "wins_holm_ref": "wins_holm_vs_hppso_default",
            "ties_holm_ref": "ties_holm_vs_hppso_default",
            "losses_holm_ref": "losses_holm_vs_hppso_default",
            "median_a12": "median_a12_vs_hppso_default",
            "median_hl_diff": "median_hl_diff_vs_hppso_default",
        }
    )
    summary = (
        sum_hppso.merge(ranks_df, on="algorithm", how="left")
        .merge(sum_def_ren, on="algorithm", how="left")
        .sort_values("friedman_rank_median")
    )
    summary.to_csv(OUT / "exp08_cec2011_summary.csv", index=False)

    prob_names = e8[["problem_num", "problem", "dimension"]].drop_duplicates()
    per_prob = per_prob.merge(prob_names, on="problem_num", how="left")
    per_prob.to_csv(OUT / "exp08_cec2011_per_problem.csv", index=False)
    (OUT / "exp08_cec2011_friedman.json").write_text(
        json.dumps({"median_based": fn_med, "mean_based": fn_mean}, indent=2), encoding="utf-8"
    )

    # T18 vs T20 paired contrast across all 16 algorithms
    t18_20_rows = []
    for algo in sorted(e8["algorithm"].unique()):
        s18 = e8[(e8["problem_num"] == 18) & (e8["algorithm"] == algo)].sort_values("seed")["best_score"].to_numpy()
        s20 = e8[(e8["problem_num"] == 20) & (e8["algorithm"] == algo)].sort_values("seed")["best_score"].to_numpy()
        diff = s20 - s18
        _, _, pr = exact_signed_rank(diff)
        hl, lo, hi = hodges_lehmann_ci(diff, n_boot=2000, seed=2026)
        t18_20_rows.append(
            {
                "algorithm": algo,
                "t18_median": float(np.median(s18)),
                "t20_median": float(np.median(s20)),
                "hl_diff_t20_minus_t18": hl,
                "ci_low": lo,
                "ci_high": hi,
                "abs_median_diff": float(abs(np.median(s20) - np.median(s18))),
                "p_raw": float(pr),
            }
        )
    t_df = pd.DataFrame(t18_20_rows)
    t_df["p_holm"] = holm_adjust(t_df["p_raw"].to_numpy())
    t_df.to_csv(OUT / "exp08_t18_vs_t20.csv", index=False)

    # EXP-04 CEC2011 fair tuning
    e4c = pd.read_csv(P2 / "exp04_cec2011_tuning" / "exp04_cec2011_eval_runs.csv")
    sum4c, _ = _summarize_runs_vs_ref(
        e4c,
        block_cols=["problem_num"],
        seed_col="seed",
        score_col="best_score",
        ref_algo="HPPSO-FairTuned",
        n_boot=2000,
        compute_all_pairs_holm=True,
    )
    piv4c = e4c.groupby(["problem_num", "algorithm"], as_index=False)["best_score"].median().pivot(
        index="problem_num", columns="algorithm", values="best_score"
    )
    fn4c = friedman_nemenyi(piv4c, alpha=0.05)
    r4c = pd.DataFrame([{"algorithm": a, "friedman_rank": float(r)} for a, r in fn4c["mean_ranks"].items()])
    sum4c.merge(r4c, on="algorithm", how="left").sort_values("friedman_rank").to_csv(
        OUT / "exp04_cec2011_stats.csv", index=False
    )
    master["exp08_cd_05"] = fn_med["cd"]


def run_nn_stats(master: dict) -> None:
    print("6/7 Analyzing EXP-11 NN CV, EXP-04 NN Tuning & EXP-12 Wall-Clock GD...")
    e11 = pd.read_csv(P2 / "exp11_nn_cv" / "exp11_nn_cv_runs.csv")
    e11["split_seed_key"] = e11["split_id"].astype(str) + "_" + e11["seed"].astype(str)
    # Minimize negative macro_f1 for classification, test_rmse for regression
    e11["loss_oriented_metric"] = np.where(e11["task"] == "Regression", e11["test_rmse"], -e11["test_macro_f1"])
    e11["display_metric"] = np.where(e11["task"] == "Regression", e11["test_rmse"], e11["test_macro_f1"])

    _, per_ds = _summarize_runs_vs_ref(
        e11,
        block_cols=["task", "dataset"],
        seed_col="split_seed_key",
        score_col="loss_oriented_metric",
        ref_algo="HPPSO",
        n_boot=2000,
        compute_all_pairs_holm=True,
    )
    ds_disp_med = (
        e11.groupby(["task", "dataset", "algorithm"], as_index=False)["display_metric"]
        .median()
        .rename(columns={"display_metric": "median_display_metric"})
    )
    per_ds = per_ds.merge(ds_disp_med, on=["task", "dataset", "algorithm"], how="left")
    per_ds.to_csv(OUT / "exp11_nn_per_dataset.csv", index=False)

    # Friedman + Nemenyi for Overall (20 ds), Classification (10), Regression (10), Gradient-Free Only (K=13)
    piv_all = e11.groupby(["dataset", "algorithm"], as_index=False)["loss_oriented_metric"].median().pivot(
        index="dataset", columns="algorithm", values="loss_oriented_metric"
    )
    piv_clf = e11[e11["task"] == "Classification"].groupby(["dataset", "algorithm"], as_index=False)[
        "loss_oriented_metric"
    ].median().pivot(index="dataset", columns="algorithm", values="loss_oriented_metric")
    piv_reg = e11[e11["task"] == "Regression"].groupby(["dataset", "algorithm"], as_index=False)[
        "loss_oriented_metric"
    ].median().pivot(index="dataset", columns="algorithm", values="loss_oriented_metric")
    gf_cols = [c for c in piv_all.columns if c not in ("Adam", "MAGD")]
    fn_all = friedman_nemenyi(piv_all, alpha=0.05)
    fn_clf = friedman_nemenyi(piv_clf, alpha=0.05)
    fn_reg = friedman_nemenyi(piv_reg, alpha=0.05)
    fn_gf = friedman_nemenyi(piv_all[gf_cols], alpha=0.05)
    (OUT / "exp11_nn_friedman.json").write_text(
        json.dumps(
            {
                "overall_k15": fn_all,
                "classification_k15": fn_clf,
                "regression_k15": fn_reg,
                "gradient_free_k13": fn_gf,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    sum11_rows = []
    for algo in sorted(e11["algorithm"].unique()):
        sub_all = per_ds[per_ds["algorithm"] == algo]
        sub_clf = sub_all[sub_all["task"] == "Classification"]
        sub_reg = sub_all[sub_all["task"] == "Regression"]
        non_ref = algo != "HPPSO"
        sig = sub_all["p_holm"] <= 0.05
        w = int(((sub_all["hl_diff"] < 0) & sig).sum()) if non_ref else 0
        lo = int(((sub_all["hl_diff"] > 0) & sig).sum()) if non_ref else 0
        sum11_rows.append(
            {
                "algorithm": algo,
                "friedman_rank_overall": float(fn_all["mean_ranks"][algo]),
                "friedman_rank_clf": float(fn_clf["mean_ranks"][algo]),
                "friedman_rank_reg": float(fn_reg["mean_ranks"][algo]),
                "friedman_rank_gf_only": float(fn_gf["mean_ranks"][algo]) if algo in fn_gf["mean_ranks"] else float("nan"),
                "wins_holm_vs_hppso": w,
                "ties_holm_vs_hppso": int(len(sub_all) - w - lo) if non_ref else int(len(sub_all)),
                "losses_holm_vs_hppso": lo,
                "median_a12_overall": float(sub_all["a12_vs_ref"].median()),
                "median_a12_clf": float(sub_clf["a12_vs_ref"].median()),
                "median_a12_reg": float(sub_reg["a12_vs_ref"].median()),
                "mean_wall_seconds": float(e11[e11["algorithm"] == algo]["wall_seconds"].mean()),
            }
        )
    pd.DataFrame(sum11_rows).sort_values("friedman_rank_overall").to_csv(OUT / "exp11_nn_summary.csv", index=False)

    # Linnerud per-target RMSE summary
    lin = e11[e11["dataset"] == "linnerud"]
    lin_cols = [
        "test_rmse_Weight",
        "test_rmse_Waist",
        "test_rmse_Pulse",
        "test_rmse_standardized_mean",
        "test_rmse",
    ]
    lin_agg = lin.groupby("algorithm", as_index=False)[lin_cols].median().sort_values("test_rmse_standardized_mean")
    lin_agg.to_csv(OUT / "exp11_linnerud_targets.csv", index=False)

    # EXP-04 NN fair tuning stats
    e4n = pd.read_csv(P2 / "exp04_nn_tuning" / "exp04_nn_eval_runs.csv")
    e4n["split_seed_key"] = e4n["split_id"].astype(str) + "_" + e4n["seed"].astype(str)
    e4n["loss_oriented_metric"] = np.where(e4n["task"] == "Regression", e4n["test_rmse"], -e4n["test_macro_f1"])
    sum4n, _ = _summarize_runs_vs_ref(
        e4n,
        block_cols=["task", "dataset"],
        seed_col="split_seed_key",
        score_col="loss_oriented_metric",
        ref_algo="HPPSO-FairTuned",
        n_boot=2000,
        compute_all_pairs_holm=True,
    )
    piv4n = e4n.groupby(["dataset", "algorithm"], as_index=False)["loss_oriented_metric"].median().pivot(
        index="dataset", columns="algorithm", values="loss_oriented_metric"
    )
    fn4n = friedman_nemenyi(piv4n, alpha=0.05)
    r4n = pd.DataFrame([{"algorithm": a, "friedman_rank_overall": float(r)} for a, r in fn4n["mean_ranks"].items()])
    sum4n.merge(r4n, on="algorithm", how="left").to_csv(OUT / "exp04_nn_stats.csv", index=False)

    # EXP-12 wall-clock matched GD
    e12 = pd.read_csv(P2 / "exp12_nn_wallclock" / "exp12_wallclock_runs.csv")
    e12["loss_oriented_metric"] = np.where(e12["task"] == "Regression", e12["test_rmse"], -e12["test_macro_f1"])
    sum12, per12 = _summarize_runs_vs_ref(
        e12,
        block_cols=["task", "dataset"],
        seed_col="split_id",
        score_col="loss_oriented_metric",
        ref_algo="HPPSO",
        n_boot=2000,
        compute_all_pairs_holm=True,
    )
    piv12_all = e12.groupby(["dataset", "algorithm"], as_index=False)["loss_oriented_metric"].median().pivot(
        index="dataset", columns="algorithm", values="loss_oriented_metric"
    )
    piv12_clf = e12[e12["task"] == "Classification"].groupby(["dataset", "algorithm"], as_index=False)[
        "loss_oriented_metric"
    ].median().pivot(index="dataset", columns="algorithm", values="loss_oriented_metric")
    piv12_reg = e12[e12["task"] == "Regression"].groupby(["dataset", "algorithm"], as_index=False)[
        "loss_oriented_metric"
    ].median().pivot(index="dataset", columns="algorithm", values="loss_oriented_metric")
    fn12_all = friedman_nemenyi(piv12_all, alpha=0.05)
    fn12_clf = friedman_nemenyi(piv12_clf, alpha=0.05)
    fn12_reg = friedman_nemenyi(piv12_reg, alpha=0.05)
    (OUT / "exp12_nn_wallclock_friedman.json").write_text(
        json.dumps({"overall": fn12_all, "classification": fn12_clf, "regression": fn12_reg}, indent=2),
        encoding="utf-8",
    )

    wall_agg = e12.groupby("algorithm", as_index=False).agg(
        median_wall_seconds=("wall_seconds", "median"),
        mean_wall_seconds=("wall_seconds", "mean"),
        median_evals=("evaluations", "median"),
        median_grad_evals=("gradient_evaluations", "median"),
    )
    overall_rows = []
    for algo in sorted(e12["algorithm"].unique()):
        sub = per12[per12["algorithm"] == algo]
        non_ref = algo != "HPPSO"
        sig = sub["p_holm"] <= 0.05
        w = int(((sub["hl_diff"] < 0) & sig).sum()) if non_ref else 0
        lo = int(((sub["hl_diff"] > 0) & sig).sum()) if non_ref else 0
        overall_rows.append(
            {
                "algorithm": algo,
                "friedman_rank_overall": float(fn12_all["mean_ranks"][algo]),
                "friedman_rank_clf": float(fn12_clf["mean_ranks"][algo]),
                "friedman_rank_reg": float(fn12_reg["mean_ranks"][algo]),
                "wins_holm_vs_hppso": w,
                "ties_holm_vs_hppso": int(len(sub) - w - lo) if non_ref else int(len(sub)),
                "losses_holm_vs_hppso": lo,
                "median_a12_vs_hppso": float(sub["a12_vs_ref"].median()),
            }
        )
    overall12 = pd.DataFrame(overall_rows).merge(wall_agg, on="algorithm", how="left").sort_values(
        "friedman_rank_overall"
    )
    overall12.to_csv(OUT / "exp12_nn_wallclock_stats.csv", index=False)
    sum12.to_csv(OUT / "exp12_nn_wallclock_by_task.csv", index=False)

    # Checkpoint win-rate curve table
    c12 = pd.read_csv(P2 / "exp12_nn_wallclock" / "exp12_wallclock_curves.csv")
    h12 = (
        e12[e12["algorithm"] == "HPPSO"]
        .groupby(["dataset", "split_id"], as_index=False)
        .agg(hppso_rmse=("test_rmse", "first"), hppso_f1=("test_macro_f1", "first"), task=("task", "first"))
    )
    mc = c12.merge(h12, on=["dataset", "split_id", "task"])
    mc["gd_beats_hppso"] = np.where(
        mc["task"] == "Regression", mc["test_rmse"] < mc["hppso_rmse"], mc["test_macro_f1"] > mc["hppso_f1"]
    )
    ckpt12 = (
        mc.groupby(["fraction", "algorithm", "task"], as_index=False)
        .agg(win_rate=("gd_beats_hppso", "mean"), median_wall_s=("wall_seconds", "median"))
    )
    ckpt12_all = (
        mc.groupby(["fraction", "algorithm"], as_index=False)
        .agg(win_rate=("gd_beats_hppso", "mean"), median_wall_s=("wall_seconds", "median"))
    )
    ckpt12_all["task"] = "Overall"
    pd.concat([ckpt12_all, ckpt12], ignore_index=True).to_csv(
        OUT / "exp12_nn_wallclock_checkpoints.csv", index=False
    )
    master["exp11_cd_05"] = fn_all["cd"]
    master["exp12_cd_05"] = fn12_all["cd"]


def run_r2_c14_analytic() -> None:
    print("7/7 Computing R2-C14 simultaneous full-vector mutation probability table...")
    df14 = simultaneous_mutation_probability(alphas=(0.05, 0.10, 0.20), q=0.5, dims=(30, 100, 300, 1000))
    df14.to_csv(OUT / "r2_c14_mutation_scaling.csv", index=False)


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    master = {}
    run_phase1_stats(master)
    run_exp05a_stats(master)
    run_exp05b_stats(master)
    run_exp06_and_exp07_stats(master)
    run_exp08_cec2011_stats(master)
    run_nn_stats(master)
    run_r2_c14_analytic()
    master["elapsed_seconds"] = float(time.perf_counter() - t0)
    (OUT / "phase3_master_stats.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"Phase 3 stats pipeline complete in {master['elapsed_seconds']:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
