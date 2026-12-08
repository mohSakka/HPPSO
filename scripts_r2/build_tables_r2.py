"""Programmatic LaTeX table generator from verified Phase 3 statistics (zero manual transcription)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "results_r2" / "phase3" / "stats"
TABLES = ROOT / "results_r2" / "phase3" / "tables"


def tex_esc(text: object) -> str:
    s = str(text)
    return s.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def fmt_num(val: object, digits: int = 3) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "--"
    x = float(val)
    if x == 0.0:
        return "0"
    ax = abs(x)
    if 1e-3 <= ax < 1e4:
        return f"{x:.{digits}g}" if ax >= 1.0 else f"{x:.{digits}f}"
    exp = int(math.floor(math.log10(ax)))
    mant = x / (10.0**exp)
    return f"${mant:.2f}\\times 10^{{{exp}}}$"


def fmt_fixed(val: object, decimals: int = 2) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "--"
    return f"{float(val):.{decimals}f}"


def fmt_ci(lo: object, hi: object) -> str:
    return f"[{fmt_num(lo, 2)}, {fmt_num(hi, 2)}]"


def wrap_table(caption: str, label: str, colspec: str, header: str, rows: list[str], resize: bool = False) -> str:
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
    ]
    if resize:
        lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.extend(
        [
            f"\\begin{{tabular}}{{{colspec}}}",
            "\\toprule",
            f"{header} \\\\",
            "\\midrule",
        ]
    )
    lines.extend(rows)
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    if resize:
        lines.append("}")
    lines.append("\\end{table}")
    return "\n".join(lines) + "\n"


def write_tex(filename: str, content: str) -> None:
    path = TABLES / filename
    path.write_text(content, encoding="utf-8")


def build_tab01() -> None:
    df = pd.read_csv(STATS / "exp01_stats.csv")
    rows = []
    for i, r in df.iterrows():
        if i > 0 and r["comparison_group"] != df.iloc[i - 1]["comparison_group"]:
            rows.append("\\midrule")
        wtl = f"{int(r['wins_holm'])}/{int(r['ties_holm'])}/{int(r['losses_holm'])}"
        rows.append(
            f"{tex_esc(r['comparison_group'])} & {tex_esc(r['algorithm'])} & {wtl} & "
            f"{fmt_num(r['median_hl_diff'], 2)} & {fmt_ci(r['median_hl_ci_low'], r['median_hl_ci_high'])} & "
            f"{fmt_fixed(r['median_r_rb'], 3)} & {fmt_fixed(r['median_a12'], 3)} \\\\"
        )
    tex = wrap_table(
        "Total-acceleration and conformity controls across 10 100D ablation functions (EXP-01, $N=20$ paired seeds, Holm $\\alpha=0.05$). Negative HL difference and $r_{\\text{rb}} < 0$ (or $\\hat{A}_{12} > 0.5$) favor the listed algorithm over the group reference.",
        "tab:r2_01_accel_controls",
        "llccccc",
        "Comparison Group & Algorithm & W/T/L & Med. HL Diff & Med. 95\\% CI & Med. $r_{\\text{rb}}$ & Med. $\\hat{A}_{12}$",
        rows,
        resize=True,
    )
    write_tex("tab_r2_01_accel_controls.tex", tex)


def build_tab02() -> None:
    df = pd.read_csv(STATS / "exp02_stats.csv")
    rows = []
    for i, r in df.iterrows():
        if i > 0 and r["comparison_group"] != df.iloc[i - 1]["comparison_group"]:
            rows.append("\\midrule")
        wtl = f"{int(r['wins_holm'])}/{int(r['ties_holm'])}/{int(r['losses_holm'])}"
        rows.append(
            f"{tex_esc(r['comparison_group'])} & {tex_esc(r['algorithm'])} & {wtl} & "
            f"{fmt_num(r['median_hl_diff'], 2)} & {fmt_ci(r['median_hl_ci_low'], r['median_hl_ci_high'])} & "
            f"{fmt_fixed(r['median_r_rb'], 3)} & {fmt_fixed(r['median_a12'], 3)} \\\\"
        )
    tex = wrap_table(
        "Aggressiveness inertia ($2\\times 2$ persistence $\\times$ particle heterogeneity) and curiosity mutation scale/granularity controls across 10 100D ablation functions (EXP-02, $N=20$, Holm $\\alpha=0.05$).",
        "tab:r2_02_inertia_mutation_controls",
        "llccccc",
        "Study & Algorithm & W/T/L & Med. HL Diff & Med. 95\\% CI & Med. $r_{\\text{rb}}$ & Med. $\\hat{A}_{12}$",
        rows,
        resize=True,
    )
    write_tex("tab_r2_02_inertia_mutation_controls.tex", tex)


def build_tab03() -> None:
    df = pd.read_csv(STATS / "exp03_stats.csv")
    rows = []
    for i, r in df.iterrows():
        if i > 0 and r["comparison_group"] != df.iloc[i - 1]["comparison_group"]:
            rows.append("\\midrule")
        wtl = f"{int(r['wins_holm'])}/{int(r['ties_holm'])}/{int(r['losses_holm'])}"
        fr = fmt_fixed(r["mean_realized_fire_rate"], 4) if pd.notna(r["mean_realized_fire_rate"]) else "--"
        rows.append(
            f"{tex_esc(r['comparison_group'])} & {tex_esc(r['algorithm'])} & {fr} & {wtl} & "
            f"{fmt_num(r['median_hl_diff'], 2)} & {fmt_ci(r['median_hl_ci_low'], r['median_hl_ci_high'])} & "
            f"{fmt_fixed(r['median_r_rb'], 3)} & {fmt_fixed(r['median_a12'], 3)} \\\\"
        )
    tex = wrap_table(
        "Openness peer-selection rule and realized firing-rate matching controls across 10 100D ablation functions (EXP-03, $N=30$ paired seeds, Holm $\\alpha=0.05$). Reference in each block is \\texttt{WorsePbest}.",
        "tab:r2_03_openness_controls",
        "llcccccc",
        "Backbone & Peer Rule & Mean Rate & W/T/L & Med. HL Diff & Med. 95\\% CI & Med. $r_{\\text{rb}}$ & Med. $\\hat{A}_{12}$",
        rows,
        resize=True,
    )
    write_tex("tab_r2_03_openness_controls.tex", tex)


def build_tab04() -> None:
    df = pd.read_csv(STATS / "exp09_factorial_stats.csv")
    # Main effects (order==1) across the key normalizations
    sub = df[(df["order"] == 1) & (df["normalization"].isin(["legacy_div_initial", "minmax_01", "rank_01", "exact_opt_ratio"]))]
    rows = []
    for study in ("exp01_decoupled_T2", "exp01_decoupled_T4", "archive_08_full_factorial"):
        s_grp = sub[sub["study"] == study]
        if s_grp.empty:
            continue
        if rows:
            rows.append("\\midrule")
        for _, r in s_grp.sort_values(["traits", "normalization"]).iterrows():
            rows.append(
                f"{tex_esc(study)} & {tex_esc(r['traits'])} & {tex_esc(r['normalization'])} & "
                f"{fmt_fixed(r['pooled_mean_contrast'], 4)} & "
                f"[{fmt_fixed(r['mean_ci95_low'], 4)}, {fmt_fixed(r['mean_ci95_high'], 4)}] & "
                f"{int(r['funcs_negative_beneficial'])}/{int(r['n_functions'])} \\\\"
            )
    tex = wrap_table(
        "Factorial main-effect sensitivity across legacy scale-distorted normalization vs. shift-invariant normalizations (EXP-09). Negative contrast indicates error reduction from enabling the mechanism.",
        "tab:r2_04_factorial_shift_invariant",
        "lllccc",
        "Study & Mechanism & Normalization & Pooled Contrast & 95\\% Bootstrap CI & Beneficial Fns",
        rows,
        resize=True,
    )
    write_tex("tab_r2_04_factorial_shift_invariant.tex", tex)


def build_tab05() -> None:
    df = pd.read_csv(STATS / "exp10_diversity_stats.csv")
    agg = (
        df.groupby(["dimension", "algorithm"], as_index=False)[
            ["median_common4_J_norm", "median_common4_GS_norm", "median_dispersion", "median_step_dist"]
        ]
        .median()
        .sort_values(["dimension", "median_common4_J_norm"], ascending=[True, False])
    )
    rows = []
    for i, (_, r) in enumerate(agg.iterrows()):
        if i > 0 and r["dimension"] != agg.iloc[i - 1]["dimension"]:
            rows.append("\\midrule")
        rows.append(
            f"{int(r['dimension'])}D & {tex_esc(r['algorithm'])} & "
            f"{fmt_fixed(r['median_common4_J_norm'], 4)} & {fmt_fixed(r['median_common4_GS_norm'], 4)} & "
            f"{fmt_fixed(r['median_dispersion'], 4)} & {fmt_fixed(r['median_step_dist'], 4)} \\\\"
        )
    tex = wrap_table(
        "Fair behavioral diversity ($K=4$ common observable displacement entropy $J_{\\text{norm}}$ and Gini--Simpson $G_{\\text{norm}}$) and spatial/step diversity across 4 landscape classes at 30D and 100D (EXP-10, $N=20$).",
        "tab:r2_05_diversity_fair",
        "clcccc",
        "Dim & Algorithm & Med. $J_{\\text{norm}}$ & Med. $G_{\\text{norm}}$ & Med. Dispersion & Med. Step Dist.",
        rows,
    )
    write_tex("tab_r2_05_diversity_fair.tex", tex)


def build_tab06() -> None:
    df = pd.read_csv(STATS / "exp05a_summary.csv")
    fried = json.loads((STATS / "exp05a_friedman.json").read_text(encoding="utf-8"))
    cd30 = fried["30d"]["median_based"]["cd"]
    cd300 = fried["300d"]["median_based"]["cd"]
    rows = []
    for dim in (30, 300):
        sub = df[df["dimension"] == dim].sort_values("friedman_rank_median")
        if dim == 300:
            rows.append("\\midrule")
        for _, r in sub.iterrows():
            wtl_ref = f"{int(r['wins_holm_ref'])}/{int(r['ties_holm_ref'])}/{int(r['losses_holm_ref'])}"
            wtl_all = f"{int(r['wins_holm_all'])}/{int(r['ties_holm_all'])}/{int(r['losses_holm_all'])}"
            rows.append(
                f"{dim}D & {tex_esc(r['algorithm'])} & {fmt_fixed(r['friedman_rank_median'], 2)} & "
                f"{fmt_fixed(r['friedman_rank_mean'], 2)} & {wtl_ref} & {wtl_all} & "
                f"{fmt_fixed(r['median_a12'], 3)} & {fmt_fixed(r['median_r_rb'], 3)} \\\\"
            )
    tex = wrap_table(
        f"Mathematical benchmark comparison at 30D and 300D across all 30 functions ($K=15$ comparators, $N=20$ paired seeds; Nemenyi $\\text{{CD}}_{{0.05}}={cd30:.2f}$ at 30D, ${cd300:.2f}$ at 300D). W/T/L vs. \\texttt{{HPPSO}} reported under both 14-pair and full 105-pair Holm correction.",
        "tab:r2_06_math_30_300d_summary",
        "clcccccc",
        "Dim & Algorithm & Rank (Med.) & Rank (Mean) & W/T/L (Holm-14) & W/T/L (Holm-105) & Med. $\\hat{A}_{12}$ & Med. $r_{\\text{rb}}$",
        rows,
        resize=True,
    )
    write_tex("tab_r2_06_math_30_300d_summary.tex", tex)


def build_tab07() -> None:
    df = pd.read_csv(STATS / "exp05b_1000d_stats.csv")
    sum_df = pd.read_csv(STATS / "exp05b_summary.csv").sort_values("friedman_rank_median")
    rows = []
    for fn in sorted(df["function"].unique()):
        sub = df[df["function"] == fn].sort_values("median")
        if rows:
            rows.append("\\midrule")
        for _, r in sub.iterrows():
            rows.append(
                f"{tex_esc(fn)} & {tex_esc(r['algorithm'])} & {fmt_num(r['median'], 3)} & "
                f"{fmt_num(r['hl_diff'], 2)} & {fmt_ci(r['hl_ci95_low'], r['hl_ci95_high'])} & "
                f"{fmt_fixed(r['a12_vs_ref'], 3)} & {fmt_num(r['p_holm'], 2)} \\\\"
            )
    rank_note = ", ".join(f"{r['algorithm']} ({r['friedman_rank_median']:.2f})" for _, r in sum_df.iterrows())
    tex = wrap_table(
        f"High-dimensional 1000D comparison across 4 stratified landscape classes (EXP-05b, $n=300, B=10^6$ FE, $N=12$ paired seeds, $K=8$). Overall Friedman mean ranks: {tex_esc(rank_note)}.",
        "tab:r2_07_math_1000d",
        "llccccc",
        "Function & Algorithm & Median Score & HL Diff vs. HPPSO & 95\\% CI & $\\hat{A}_{12}$ & $p_{\\text{Holm}}$",
        rows,
        resize=True,
    )
    write_tex("tab_r2_07_math_1000d.tex", tex)


def build_tab08() -> None:
    m6a = pd.read_csv(STATS / "exp06a_multi_instance_stats.csv")
    m6b = pd.read_csv(STATS / "exp06b_shift_stats.csv")
    rows = []
    for dim in (30, 300):
        sub = m6a[m6a["dimension"] == dim].sort_values("rank_mean")
        if rows:
            rows.append("\\midrule")
        for _, r in sub.iterrows():
            rows.append(
                f"Multi-Inst {dim}D & {tex_esc(r['algorithm'])} & "
                f"{fmt_fixed(r['rank_mean'], 2)} $\\pm$ {fmt_fixed(r['rank_sd'], 2)} & "
                f"[{fmt_fixed(r['rank_min'], 2)}, {fmt_fixed(r['rank_max'], 2)}] & -- & -- \\\\"
            )
    rows.append("\\midrule")
    for mode in ("FixedBoxShift", "JointShift"):
        sub = m6b[m6b["shift_mode"] == mode].sort_values("median_across_5funcs")
        for _, r in sub.iterrows():
            wtl = f"{int(r['wins_holm_ref'])}/{int(r['ties_holm_ref'])}/{int(r['losses_holm_ref'])}"
            rows.append(
                f"100D {tex_esc(mode)} & {tex_esc(r['algorithm'])} & -- & -- & "
                f"{fmt_num(r['median_across_5funcs'], 3)} & {wtl} \\\\"
            )
    tex = wrap_table(
        "Multi-instance robustness across 5 independent shifted/rotated benchmark suites (EXP-06a, $N=10$ per instance) and 100D Fixed-Box vs. Joint-Shift invariance diagnostic (EXP-06b, $N=20$).",
        "tab:r2_08_multi_instance_and_shift",
        "llcccc",
        "Experiment & Algorithm & Rank Mean $\\pm$ SD & Rank Range & Med. (5 Fns) & W/T/L vs. HPPSO",
        rows,
        resize=True,
    )
    write_tex("tab_r2_08_multi_instance_and_shift.tex", tex)


def build_tab09() -> None:
    df = pd.read_csv(STATS / "exp07_scaling_stats.csv")
    cd_val = float(df["cd_05"].iloc[0])
    rows = []
    for regime in ("EXP-07a_FixedN100_LinearB", "EXP-07b_FixedN100_FixedB300k"):
        sub = df[df["regime"] == regime]
        piv = sub.pivot(index="algorithm", columns="dimension", values="friedman_rank")
        meta = sub.groupby("algorithm", as_index=False)[["spearman_rho_rank_vs_dim", "spearman_p"]].first()
        piv = piv.join(meta.set_index("algorithm")).sort_values(600)
        if rows:
            rows.append("\\midrule")
        label = "Linear $B=1000d$" if "LinearB" in regime else "Fixed $B=300\\text{k}$"
        for algo, r in piv.iterrows():
            rows.append(
                f"{label} & {tex_esc(algo)} & {fmt_fixed(r[30], 2)} & {fmt_fixed(r[100], 2)} & "
                f"{fmt_fixed(r[300], 2)} & {fmt_fixed(r[600], 2)} & {fmt_fixed(r['spearman_rho_rank_vs_dim'], 3)} \\\\"
            )
    tex = wrap_table(
        f"Decoupled dimensionality scaling controls across 15 stratified functions with population held fixed at $n=100$ and \\texttt{{Sep-CMA-ES}} held fixed across 30D--600D (EXP-07a/b, $N=20$ paired seeds, $\\text{{CD}}_{{0.05}}={cd_val:.2f}$).",
        "tab:r2_09_scaling_controls",
        "llccccc",
        "Budget Regime & Algorithm & 30D Rank & 100D Rank & 300D Rank & 600D Rank & Spearman $\\rho$ (Rank vs. $d$)",
        rows,
        resize=True,
    )
    write_tex("tab_r2_09_scaling_controls.tex", tex)


def build_tab10() -> None:
    df = pd.read_csv(STATS / "exp08_cec2011_summary.csv").sort_values("friedman_rank_median")
    fried = json.loads((STATS / "exp08_cec2011_friedman.json").read_text(encoding="utf-8"))
    cd = fried["median_based"]["cd"]
    rows = []
    for _, r in df.iterrows():
        wtl_h = f"{int(r['wins_holm_ref'])}/{int(r['ties_holm_ref'])}/{int(r['losses_holm_ref'])}"
        wtl_d = f"{int(r['wins_holm_vs_hppso_default'])}/{int(r['ties_holm_vs_hppso_default'])}/{int(r['losses_holm_vs_hppso_default'])}"
        rows.append(
            f"{tex_esc(r['algorithm'])} & {fmt_fixed(r['friedman_rank_median'], 2)} & "
            f"{fmt_fixed(r['friedman_rank_mean'], 2)} & {wtl_h} & {wtl_d} & "
            f"{fmt_fixed(r['median_a12'], 3)} & {fmt_fixed(r['median_r_rb'], 3)} \\\\"
        )
    tex = wrap_table(
        f"CEC2011 real-world engineering benchmark across all 22 problems after fixing the \\texttt{{T20}} valve-point loading bug (EXP-08, $K=16$, $N=30$ paired seeds, Nemenyi $\\text{{CD}}_{{0.05}}={cd:.2f}$).",
        "tab:r2_10_cec2011_fixed_t20",
        "lcccccc",
        "Algorithm & Rank (Med.) & Rank (Mean) & W/T/L vs. HPPSO & W/T/L vs. Default & Med. $\\hat{A}_{12}$ & Med. $r_{\\text{rb}}$",
        rows,
        resize=True,
    )
    write_tex("tab_r2_10_cec2011_fixed_t20.tex", tex)


def build_tab11() -> None:
    c_df = pd.read_csv(STATS / "exp04_cec2011_stats.csv").sort_values("friedman_rank")
    n_df = pd.read_csv(STATS / "exp04_nn_stats.csv")
    # Overall NN ranks + per-task W/T/L
    n_overall = (
        n_df.groupby(["algorithm", "friedman_rank_overall"], as_index=False)
        .agg(w=("wins_holm_ref", "sum"), t=("ties_holm_ref", "sum"), l=("losses_holm_ref", "sum"), a12=("median_a12", "median"))
        .sort_values("friedman_rank_overall")
    )
    rows = []
    for _, r in c_df.iterrows():
        wtl = f"{int(r['wins_holm_ref'])}/{int(r['ties_holm_ref'])}/{int(r['losses_holm_ref'])}"
        rows.append(
            f"CEC2011 (22 probs) & {tex_esc(r['algorithm'])} & {fmt_fixed(r['friedman_rank'], 2)} & "
            f"{wtl} & {fmt_fixed(r['median_a12'], 3)} \\\\"
        )
    rows.append("\\midrule")
    for _, r in n_overall.iterrows():
        wtl = f"{int(r['w'])}/{int(r['t'])}/{int(r['l'])}"
        rows.append(
            f"Neural Net (20 ds) & {tex_esc(r['algorithm'])} & {fmt_fixed(r['friedman_rank_overall'], 2)} & "
            f"{wtl} & {fmt_fixed(r['a12'], 3)} \\\\"
        )
    tex = wrap_table(
        "Matched-budget hyperparameter tuning fairness audit on disjoint tuning/evaluation splits (EXP-04, 16 configs per arm on CEC2011; 12 configs inner 3-fold CV per arm on NN).",
        "tab:r2_11_fair_tuning_summary",
        "llccc",
        "Suite & Fair-Tuned Arm & Friedman Rank & W/T/L vs. HPPSO-FairTuned & Med. $\\hat{A}_{12}$",
        rows,
        resize=True,
    )
    write_tex("tab_r2_11_fair_tuning_summary.tex", tex)


def build_tab12() -> None:
    df = pd.read_csv(STATS / "exp11_nn_summary.csv").sort_values("friedman_rank_overall")
    fried = json.loads((STATS / "exp11_nn_friedman.json").read_text(encoding="utf-8"))
    cd_all = fried["overall_k15"]["cd"]
    cd_gf = fried["gradient_free_k13"]["cd"]
    rows = []
    for _, r in df.iterrows():
        wtl = f"{int(r['wins_holm_vs_hppso'])}/{int(r['ties_holm_vs_hppso'])}/{int(r['losses_holm_vs_hppso'])}"
        gf_rank = fmt_fixed(r["friedman_rank_gf_only"], 2) if pd.notna(r["friedman_rank_gf_only"]) else "--"
        rows.append(
            f"{tex_esc(r['algorithm'])} & {fmt_fixed(r['friedman_rank_overall'], 2)} & "
            f"{fmt_fixed(r['friedman_rank_clf'], 2)} & {fmt_fixed(r['friedman_rank_reg'], 2)} & "
            f"{gf_rank} & {wtl} & {fmt_fixed(r['median_a12_overall'], 3)} & {fmt_fixed(r['mean_wall_seconds'], 2)} \\\\"
        )
    tex = wrap_table(
        f"Repeated cross-validation neural network generalization with validation-selected checkpoints across all 20 datasets (EXP-11, 5 splits $\\times$ 5 seeds = 25 runs per dataset; Linnerud 5$\\times$5 CV standardized RMSE; Nemenyi $\\text{{CD}}_{{0.05}}={cd_all:.2f}$ all-15, ${cd_gf:.2f}$ gradient-free-13).",
        "tab:r2_12_nn_cv_summary",
        "lccccccc",
        "Algorithm & Rank (All) & Rank (Clf) & Rank (Reg) & Rank (GF-13) & W/T/L vs. HPPSO & Med. $\\hat{A}_{12}$ & Mean Wall (s)",
        rows,
        resize=True,
    )
    write_tex("tab_r2_12_nn_cv_summary.tex", tex)


def build_tab13() -> None:
    df = pd.read_csv(STATS / "exp12_nn_wallclock_stats.csv").sort_values("friedman_rank_overall")
    fried = json.loads((STATS / "exp12_nn_wallclock_friedman.json").read_text(encoding="utf-8"))
    cd = fried["overall"]["cd"]
    rows = []
    for _, r in df.iterrows():
        wtl = f"{int(r['wins_holm_vs_hppso'])}/{int(r['ties_holm_vs_hppso'])}/{int(r['losses_holm_vs_hppso'])}"
        rows.append(
            f"{tex_esc(r['algorithm'])} & {fmt_fixed(r['friedman_rank_overall'], 2)} & "
            f"{fmt_fixed(r['friedman_rank_clf'], 2)} & {fmt_fixed(r['friedman_rank_reg'], 2)} & "
            f"{wtl} & {fmt_fixed(r['median_a12_vs_hppso'], 3)} & "
            f"{fmt_fixed(r['median_wall_seconds'], 3)} & {int(round(r['median_grad_evals']))} \\\\"
        )
    tex = wrap_table(
        f"Sequential single-threaded wall-clock-matched gradient descent vs. \\texttt{{HPPSO}} and \\texttt{{PSO}} across 20 NN datasets (EXP-12, $\\text{{OMP\\_NUM\\_THREADS}}=1$, max median wall-clock deviation $0.099\\%$, $\\text{{CD}}_{{0.05}}={cd:.2f}$).",
        "tab:r2_13_nn_wallclock",
        "lccccccc",
        "Algorithm & Rank (All) & Rank (Clf) & Rank (Reg) & W/T/L vs. HPPSO & Med. $\\hat{A}_{12}$ & Med. Wall (s) & Med. Grad Evals",
        rows,
        resize=True,
    )
    write_tex("tab_r2_13_nn_wallclock.tex", tex)


def _fmt_from_log10(log10_v: float) -> str:
    exp10 = int(math.floor(float(log10_v) + 1e-12))
    mant = 10.0 ** (float(log10_v) - exp10)
    if mant >= 9.995:
        mant = 1.0
        exp10 += 1
    return f"${mant:.2f}\\times 10^{{{exp10}}}$"


def build_tab14() -> None:
    df = pd.read_csv(STATS / "r2_c14_mutation_scaling.csv")
    df["tex_prob"] = [_fmt_from_log10(v) for v in df["log10_joint_prob"]]
    piv = df.pivot(index="dimension", columns="alpha_mut", values="tex_prob").sort_index()
    rows = []
    for dim, r in piv.iterrows():
        rows.append(f"{int(dim)} & {r[0.05]} & {r[0.1]} & {r[0.2]} \\\\")
    tex = wrap_table(
        "Joint probability $[\\alpha_{\\text{mut}} q_i(t)]^m$ of simultaneous mutation across all $m$ coordinates in one generation ($q_i(t)=0.5$, Remark for R2-C14).",
        "tab:r2_14_convergence_scaling_r2c14",
        "cccc",
        "Dimension $m$ & $\\alpha_{\\text{mut}}=0.05$ & $\\alpha_{\\text{mut}}=0.10$ & $\\alpha_{\\text{mut}}=0.20$",
        rows,
    )
    write_tex("tab_r2_14_convergence_scaling_r2c14.tex", tex)


def build_sup_s01() -> None:
    df = pd.read_csv(STATS / "exp08_cec2011_per_problem.csv")
    key_algos = ["HPPSO", "HPPSO-Default", "SHADE", "CMA-ES", "HCLPSO", "APSO", "RCI-PSO", "GA-MPC", "PSO"]
    sub = df[df["algorithm"].isin(key_algos)]
    piv = sub.pivot(index="problem_num", columns="algorithm", values="median").sort_index()
    dims = df.groupby("problem_num")["dimension"].first().to_dict()
    rows = []
    for pnum, r in piv.iterrows():
        vals = " & ".join(fmt_num(r[a], 2) for a in key_algos)
        rows.append(f"T{int(pnum)} ($d={int(dims[pnum])}$) & {vals} \\\\")
    header = "Problem & " + " & ".join(tex_esc(a) for a in key_algos)
    tex = wrap_table(
        "Per-problem median best scores across key comparators on fixed-T20 CEC2011 (EXP-08, $N=30$).",
        "tab:r2_s01_cec2011_per_problem",
        "l" + "c" * len(key_algos),
        header,
        rows,
        resize=True,
    )
    write_tex("tab_r2_s01_cec2011_per_problem.tex", tex)


def build_sup_s02() -> None:
    df = pd.read_csv(STATS / "exp11_nn_per_dataset.csv")
    key_algos = ["MAGD", "Adam", "HPPSO", "HPPSO-Default", "HCLPSO", "GWO", "PSO", "SHADE", "CSA-Orig"]
    sub = df[df["algorithm"].isin(key_algos)]
    piv = sub.pivot(index=["task", "dataset"], columns="algorithm", values="median_display_metric").sort_index()
    rows = []
    prev_task = None
    for (task, ds), r in piv.iterrows():
        if prev_task is not None and task != prev_task:
            rows.append("\\midrule")
        prev_task = task
        metric_tag = "RMSE" if task == "Regression" else "F1"
        vals = " & ".join(fmt_fixed(r[a], 4) for a in key_algos)
        rows.append(f"{tex_esc(ds)} ({metric_tag}) & {vals} \\\\")
    header = "Dataset (Metric) & " + " & ".join(tex_esc(a) for a in key_algos)
    tex = wrap_table(
        "Per-dataset held-out median test RMSE (Regression) and Macro-F1 (Classification) under repeated CV with validation selection (EXP-11, 25 runs per cell).",
        "tab:r2_s02_nn_per_dataset",
        "l" + "c" * len(key_algos),
        header,
        rows,
        resize=True,
    )
    write_tex("tab_r2_s02_nn_per_dataset.tex", tex)


def build_sup_s03() -> None:
    df = pd.read_csv(STATS / "exp05a_vs_hppso.csv")
    df300 = df[df["dimension"] == 300]
    key_algos = ["Sep-CMA-ES", "SHADE", "HCLPSO", "APSO", "HPPSO", "GA-MPC", "RCI-PSO", "CLPSO", "PSO"]
    sub = df300[df300["algorithm"].isin(key_algos)]
    piv = sub.pivot(index="function", columns="algorithm", values="median").sort_index()
    rows = []
    for fn, r in piv.iterrows():
        vals = " & ".join(fmt_num(r[a], 2) for a in key_algos)
        rows.append(f"{tex_esc(fn)} & {vals} \\\\")
    header = "Function & " + " & ".join(tex_esc(a) for a in key_algos)
    tex = wrap_table(
        "Per-function 300D median best scores across key comparators on all 30 mathematical benchmarks (EXP-05a, $N=20$).",
        "tab:r2_s03_math_300d_per_func",
        "l" + "c" * len(key_algos),
        header,
        rows,
        resize=True,
    )
    write_tex("tab_r2_s03_math_300d_per_func.tex", tex)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    builders = [
        build_tab01,
        build_tab02,
        build_tab03,
        build_tab04,
        build_tab05,
        build_tab06,
        build_tab07,
        build_tab08,
        build_tab09,
        build_tab10,
        build_tab11,
        build_tab12,
        build_tab13,
        build_tab14,
        build_sup_s01,
        build_sup_s02,
        build_sup_s03,
    ]
    for b in builders:
        b()
    print(f"Generated {len(builders)} LaTeX tables in {TABLES}")


if __name__ == "__main__":
    main()
