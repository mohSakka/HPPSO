"""Publication-grade matplotlib figure generator for Major Revision (Phase 3)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "results_r2" / "phase3" / "stats"
P2 = ROOT / "results_r2" / "phase2"
FIGS = ROOT / "results_r2" / "phase3" / "figures"

# Colorblind-safe Okabe-Ito palette
OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#111111",
    "grey": "#7A7A7A",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)



# Reader-facing names are independent of the experiment identifiers stored in data.
DISPLAY_NAMES = {'PSO_Acc2': 'PSO (T=2)', 'PSOAcc2': 'PSO (T=2)', 'PSO-Acc2': 'PSO (T=2)', 'PSO_Acc4': 'PSO (T=4)', 'HPPSO_Acc2': 'HPPSO (T=2)', 'HPPSO_Acc4': 'HPPSO (T=4)', 'PSO_Conf_Ind_Acc2': 'Individual conformity (T=2)', 'PSO_Conf_Uniform_Acc2': 'Uniform conformity (T=2)', 'PSO_Agg_Ind_Persist': 'Persistent individual inertia', 'PSO_Agg_Shared_Persist': 'Persistent shared inertia', 'PSO_Agg_Ind_PerIter': 'Resampled each iteration individual inertia', 'PSO_w065': 'Fixed inertia', 'PSO_RIW': 'PSO-RIW', 'PSO_m_Orig': 'PSO-m', 'Mut_None': 'No mutation', 'Mut_Curio_Ind': 'Individual-rate coordinate mutation', 'Mut_Coord_Fixed025': 'Fixed-rate coordinate mutation', 'Mut_Coord_SharedIter': 'Shared-rate coordinate mutation', 'Mut_Particle_MatchedScale': 'Matched-scale particle mutation', 'Mut_PSOm_Orig': 'PSO-m', 'NoOpen': 'No peer attraction', 'WorsePbest': 'Worse-peer personal best', 'BetterPbest': 'Better-peer personal best', 'AnyPbest': 'Unconditional personal best', 'RandomHalfPbest': 'Random half-rate personal best', 'RandomMatchedPbest': 'Rate-matched random personal best', 'WorseCurrent': 'Worse-peer current position', 'CSA-Orig': 'Canonical CSA', 'CSA-Mod': 'Modified CSA', 'HPPSO-Default': 'HPPSO (default)', 'legacy_div_initial': 'Initial-cost', 'minmax_01': 'Min--max', 'rank_01': 'Rank', 'exact_opt_ratio': 'Optimum-referenced', 'exp01_decoupled_T2': 'Fixed acceleration 2', 'exp01_decoupled_T4': 'Fixed acceleration 4', 'archive_08_full_factorial': 'Full factorial', 'accel_vs_PSO_Acc4': 'PSO (T=4)', 'accel_vs_PSO_Acc2': 'PSO (T=2)', 'inertia_Acc4': 'Inertia (T=4)', 'inertia_Acc2': 'Inertia (T=2)', 'mutation_vs_Curio': 'Mutation', 'openness_PSOAcc2': 'PSO (T=2)', 'openness_HPPSO': 'HPPSO', 'PSO_Agg_Ind_Persist_Acc2': 'Persistent individual inertia (T=2)', 'PSO_Agg_Ind_Persist_Acc4': 'Persistent individual inertia (T=4)', 'PSO_Agg_Shared_Persist_Acc2': 'Persistent shared inertia (T=2)', 'PSO_Agg_Shared_Persist_Acc4': 'Persistent shared inertia (T=4)', 'PSO_Agg_Ind_PerIter_Acc2': 'Resampled each iteration individual inertia (T=2)', 'PSO_Agg_Ind_PerIter_Acc4': 'Resampled each iteration individual inertia (T=4)', 'PSO_w065_Acc2': 'Fixed inertia (T=2)', 'PSO_w065_Acc4': 'Fixed inertia (T=4)', 'PSO_RIW_Acc2': 'PSO-RIW (T=2)', 'PSO_RIW_Acc4': 'PSO-RIW (T=4)', 'PSOAcc2_NoOpen': 'No peer attraction', 'PSOAcc2_WorsePbest': 'Worse-peer personal best', 'PSOAcc2_BetterPbest': 'Better-peer personal best', 'PSOAcc2_AnyPbest': 'Unconditional personal best', 'PSOAcc2_RandomHalfPbest': 'Random half-rate personal best', 'PSOAcc2_RandomMatchedPbest': 'Rate-matched random personal best', 'PSOAcc2_WorseCurrent': 'Worse-peer current position', 'HPPSO_NoOpen': 'No peer attraction', 'HPPSO_WorsePbest': 'Worse-peer personal best', 'HPPSO_BetterPbest': 'Better-peer personal best', 'HPPSO_AnyPbest': 'Unconditional personal best', 'HPPSO_RandomHalfPbest': 'Random half-rate personal best', 'HPPSO_RandomMatchedPbest': 'Rate-matched random personal best', 'HPPSO_WorseCurrent': 'Worse-peer current position', 'SHADE-FairTuned': 'SHADE (matched tuning)', 'HCLPSO-FairTuned': 'HCLPSO (matched tuning)', 'PSO-FairTuned': 'PSO (matched tuning)', 'HPPSO-FairTuned': 'HPPSO (matched tuning)', 'Adam-FairTuned': 'Adam (matched tuning)', 'Adam-Tuned-WallMatched': 'Adam (tuned)', 'Adam-Default-WallMatched': 'Adam (default)', 'MAGD-WallMatched': 'MAGD', 'PSO-WallMatched': 'PSO'}

def _display_text(value: str) -> str:
    import re
    text = value
    if text in DISPLAY_NAMES:
        return DISPLAY_NAMES[text]
    for key, label in sorted(DISPLAY_NAMES.items(), key=lambda pair: -len(pair[0])):
        text = text.replace(key, label)
    text = re.sub(r"\s*\(EXP-\d+[ab]?(?:/[ab])?\)", "", text)
    text = text.replace("Legacy /|b0|", "Initial-cost normalization")
    text = text.replace("Original Factorial (08)", "Full factorial design")
    text = text.replace("Shift-Invariant Factorial Main Effects vs. Legacy Scale Artifact", "Sensitivity of factorial main effects to normalization")
    text = text.replace("Fixed-T20 CEC2011", "CEC2011")
    text = text.replace("Interior Shift Diagnostic: Origin Bias on GWO", "Final errors under two translation conventions")
    text = text.replace("FixedBoxShift", "Translation within fixed bounds").replace("JointShift", "Joint translation")
    text = text.replace("Action-Space Motion Entropy", "Displacement-state entropy")
    text = text.replace("Repeated-CV NN Performance Across Tasks", "Neural-network performance under repeated validation")
    text = text.replace("Matched-Budget Inner-CV / Disjoint Tuning", "Held-out performance after matched-budget tuning")
    text = text.replace("1.0 (Identical T18 == T20 bug)", "1.0: equal T18 and T20 costs")
    text = text.replace("Fixed T20 (Case 3 w/ Valve-Point)", "T20 (Case 3 with valve-point term)")
    text = text.replace("Fixed-T20 Valve-Point Loading Impact Across K=16 Arms", "T20 valve-point term: K=16 configurations")
    text = text.replace("Fixed T20", "T20").replace(" ds)", " datasets)")
    text = text.replace("Firing Rate", "Activation rate")
    return text

def _save(fig: plt.Figure, stem: str) -> None:
    from matplotlib.text import Text
    # Fix categorical tick labels before saving; numeric axes are left unchanged.
    for ax in fig.axes:
        for direction in ("x", "y"):
            labels = getattr(ax, f"get_{direction}ticklabels")()
            before = [label.get_text() for label in labels]
            after = [_display_text(label) for label in before]
            if after != before:
                ticks = getattr(ax, f"get_{direction}ticks")()
                getattr(ax, f"set_{direction}ticks")(ticks, after)
        for artist in ax.findobj(match=Text):
            artist.set_text(_display_text(artist.get_text()))
    for artist in fig.texts:
        artist.set_text(_display_text(artist.get_text()))
    for legend in fig.legends:
        for artist in legend.get_texts():
            artist.set_text(_display_text(artist.get_text()))
    # Longer scientific names need additional panel space.
    if stem == "fig_r2_01_mechanistic_controls":
        fig.set_size_inches(21, 6)
        fig.tight_layout(w_pad=2.5)
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(FIGS / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _draw_cd_panel(ax: plt.Axes, fn_dict: dict, title: str, highlight: str = "HPPSO") -> None:
    """Draw a clean horizontal Demšar Critical Difference diagram on ax."""
    ranks = pd.Series(fn_dict["mean_ranks"]).sort_values(ascending=True)
    k = len(ranks)
    cd = float(fn_dict["cd"])

    ax.set_xlim(0.5, k + 0.5)
    y_axis = 0.0
    ax.hlines(y_axis, 1, k, color="#222222", lw=1.3)
    for tick in range(1, k + 1):
        ax.vlines(tick, y_axis - 0.08, y_axis + 0.08, color="#222222", lw=1.0)
        ax.text(tick, y_axis + 0.16, str(tick), ha="center", va="bottom", fontsize=8)

    # CD scale bar above axis
    cd_x0 = 1.0
    cd_x1 = min(k, 1.0 + cd)
    y_cd = 0.72
    ax.hlines(y_cd, cd_x0, cd_x1, color=OKABE_ITO["vermilion"], lw=2.2)
    ax.vlines([cd_x0, cd_x1], y_cd - 0.08, y_cd + 0.08, color=OKABE_ITO["vermilion"], lw=1.8)
    ax.text(0.5 * (cd_x0 + cd_x1), y_cd + 0.12, f"CD = {cd:.2f} ($\\alpha=0.05$)", ha="center", va="bottom",
            fontsize=8.5, color=OKABE_ITO["vermilion"], fontweight="bold")

    # Maximal cliques of non-significantly different algorithms
    names = list(ranks.index)
    vals = list(ranks.values)
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and (vals[j + 1] - vals[i]) <= cd:
            j += 1
        if j > i:
            if not any(ci <= i and cj >= j for ci, cj in cliques):
                cliques.append((i, j))

    clique_gap = 0.16
    for idx_c, (ci, cj) in enumerate(cliques):
        yc = -0.25 - idx_c * clique_gap
        ax.hlines(yc, vals[ci], vals[cj], color="#333333", lw=2.8, alpha=0.85)

    y_drop_base = -0.25 - max(1, len(cliques)) * clique_gap - 0.18
    left_n = (k + 1) // 2
    row_step = 0.34

    # Top-ranked (left) vs bottom-ranked (right) split cleanly below cliques
    for idx, (algo, rval) in enumerate(zip(names, vals)):
        is_hl = algo in (highlight, "HPPSO-Default")
        col = OKABE_ITO["blue"] if algo == highlight else (OKABE_ITO["green"] if algo == "HPPSO-Default" else "#222222")
        fw = "bold" if is_hl else "normal"
        if idx < left_n:
            lvl = idx
            y_txt = y_drop_base - lvl * row_step
            x_txt = 0.65
            ax.plot([rval, rval, x_txt + 0.05], [y_axis, y_txt, y_txt], color=col, lw=1.0 if is_hl else 0.75, alpha=0.85)
            ax.text(x_txt, y_txt, f"{algo} ({rval:.2f})", ha="right", va="center", fontsize=8.0, color=col, fontweight=fw)
        else:
            lvl = (k - 1) - idx
            y_txt = y_drop_base - lvl * row_step
            x_txt = k + 0.35
            ax.plot([rval, rval, x_txt - 0.05], [y_axis, y_txt, y_txt], color=col, lw=1.0 if is_hl else 0.75, alpha=0.85)
            ax.text(x_txt, y_txt, f"({rval:.2f}) {algo}", ha="left", va="center", fontsize=8.0, color=col, fontweight=fw)

    min_y = y_drop_base - max(left_n, k - left_n) * row_step - 0.25
    ax.set_xlim(1 - k * 0.27, k + k * 0.27)
    ax.set_ylim(min_y, 1.15)
    ax.set_yticks([])
    ax.set_xticks([])
    for sp in ("left", "right", "top", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.set_title(title, pad=6)


def fig01_mechanistic_controls() -> None:
    e1 = pd.read_csv(STATS / "exp01_stats.csv")
    e2 = pd.read_csv(STATS / "exp02_stats.csv")
    e3 = pd.read_csv(STATS / "exp03_stats.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    txt_bbox = dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.88)

    # Panel A: EXP-01 (vs PSO_Acc4)
    p1 = e1[e1["comparison_group"] == "accel_vs_PSO_Acc4"].sort_values("median_a12")
    cols1 = [OKABE_ITO["blue"] if "HPPSO" in a else (OKABE_ITO["orange"] if "Conf" in a else OKABE_ITO["grey"]) for a in p1["algorithm"]]
    axes[0].barh(p1["algorithm"], p1["median_a12"], color=cols1, edgecolor="#222222", lw=0.6)
    axes[0].axvline(0.5, color=OKABE_ITO["black"], ls="--", lw=1.0, zorder=2)
    axes[0].set_xlim(0, 1.18)
    axes[0].set_xlabel(r"Median Vargha-Delaney $\hat{A}_{12}$ vs. PSO (T=4)")
    axes[0].set_title("A. Total Acceleration & Conformity (EXP-01)")
    for y, (_, r) in enumerate(p1.iterrows()):
        axes[0].text(r["median_a12"] + 0.025, y, f"{int(r['wins_holm'])}W/{int(r['losses_holm'])}L",
                     va="center", fontsize=7.6, bbox=txt_bbox, zorder=4)

    # Panel B: EXP-02 (Inertia Acc4 + Mutation)
    p2a = e2[e2["comparison_group"] == "inertia_Acc4"].copy()
    p2b = e2[e2["comparison_group"] == "mutation_vs_Curio"].copy()
    p2 = pd.concat([p2a, p2b], ignore_index=True)
    cols2 = [OKABE_ITO["green"] if a in ("PSO_Agg_Ind_Persist_Acc4", "Mut_Curio_Ind") else OKABE_ITO["sky"] for a in p2["algorithm"]]
    axes[1].barh(p2["algorithm"], p2["median_a12"], color=cols2, edgecolor="#222222", lw=0.6)
    axes[1].axhline(len(p2a) - 0.5, color="#888888", ls=":", lw=1.0)
    axes[1].axvline(0.5, color=OKABE_ITO["black"], ls="--", lw=1.0, zorder=2)
    axes[1].set_xlim(0, 1.18)
    axes[1].set_xlabel(r"Median $\hat{A}_{12}$ vs. Reference Control")
    axes[1].set_title("B. Inertia Persistence & Mutation Scale (EXP-02)")
    for y, (_, r) in enumerate(p2.iterrows()):
        axes[1].text(r["median_a12"] + 0.025, y, f"{int(r['wins_holm'])}W/{int(r['losses_holm'])}L",
                     va="center", fontsize=7.6, bbox=txt_bbox, zorder=4)

    # Panel C: EXP-03 (Openness in PSOAcc2 & HPPSO)
    p3 = e3[e3["comparison_group"] == "openness_HPPSO"].sort_values("median_a12")
    cols3 = [OKABE_ITO["vermilion"] if "AnyPbest" in a else (OKABE_ITO["blue"] if "WorsePbest" in a else OKABE_ITO["purple"]) for a in p3["algorithm"]]
    axes[2].barh([a.replace("HPPSO_", "") for a in p3["algorithm"]], p3["median_a12"], color=cols3, edgecolor="#222222", lw=0.6)
    axes[2].axvline(0.5, color=OKABE_ITO["black"], ls="--", lw=1.0, zorder=2)
    axes[2].set_xlim(0, 1.18)
    axes[2].set_xlabel(r"Median $\hat{A}_{12}$ vs. worse-peer personal best (HPPSO)")
    axes[2].set_title("C. Peer Selection & Firing Rate (EXP-03)")
    for y, (_, r) in enumerate(p3.iterrows()):
        axes[2].text(r["median_a12"] + 0.025, y, f"{int(r['wins_holm'])}W/{int(r['losses_holm'])}L",
                     va="center", fontsize=7.6, bbox=txt_bbox, zorder=4)

    fig.tight_layout(w_pad=2.5)
    _save(fig, "fig_r2_01_mechanistic_controls")


def fig02_factorial_sensitivity() -> None:
    df = pd.read_csv(STATS / "exp09_factorial_stats.csv")
    sub = df[(df["order"] == 1) & (df["normalization"].isin(["legacy_div_initial", "minmax_01", "rank_01"]))]
    traits = ["curiosity", "conformity", "aggressiveness", "openness"]
    norms = ["legacy_div_initial", "minmax_01", "rank_01"]
    norm_labels = {"legacy_div_initial": "Legacy /|b0|", "minmax_01": "Min-Max [0,1]", "rank_01": "Rank [0,1]"}
    studies = [("exp01_decoupled_T2", "Decoupled Total=2"), ("exp01_decoupled_T4", "Decoupled Total=4"), ("archive_08_full_factorial", "Original Factorial (08)")]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.7), sharey=False)
    x = np.arange(len(traits))
    w = 0.25
    colors = [OKABE_ITO["vermilion"], OKABE_ITO["blue"], OKABE_ITO["green"]]
    for ax, (st, title) in zip(axes, studies):
        st_df = sub[sub["study"] == st]
        for j, (nrm, col) in enumerate(zip(norms, colors)):
            vals = []
            for t in traits:
                row = st_df[(st_df["traits"] == t) & (st_df["normalization"] == nrm)]
                vals.append(float(row["pooled_mean_contrast"].iloc[0]) if not row.empty else 0.0)
            ax.bar(x + (j - 1) * w, vals, width=w, color=col, label=norm_labels[nrm], edgecolor="#222222", lw=0.5)
        ax.axhline(0.0, color="#222222", lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([t.capitalize() for t in traits], rotation=18, ha="right")
        ax.set_title(title)
        ax.set_ylabel("Pooled Main-Effect Contrast\n(Negative = Reduces Error)")
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Shift-Invariant Factorial Main Effects vs. Legacy Scale Artifact (EXP-09)", fontweight="bold", y=0.99)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.87], w_pad=2.0)
    _save(fig, "fig_r2_02_factorial_sensitivity")


def fig03_diversity_fair() -> None:
    df = pd.read_csv(STATS / "exp10_diversity_stats.csv")
    d100 = df[df["dimension"] == 100].copy()
    funcs = ["f1_sphere", "f22_rotated_ellipsoid", "f13_michalewicz", "f25_composition"]
    fn_labels = {"f1_sphere": "Sphere", "f22_rotated_ellipsoid": "Rot. Ellipsoid", "f13_michalewicz": "Michalewicz", "f25_composition": "Composition"}
    algos = ["HPPSO", "PSO_Acc4", "PSO_Acc2", "PSO_m_Orig", "PSO_RIW", "HCLPSO", "APSO"]
    colors = [OKABE_ITO["blue"], OKABE_ITO["black"], OKABE_ITO["grey"], OKABE_ITO["orange"], OKABE_ITO["sky"], OKABE_ITO["green"], OKABE_ITO["purple"]]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0))
    x = np.arange(len(funcs))
    w = 0.115
    for idx_m, (col_name, ylabel, title) in enumerate([
        ("median_common4_J_norm", r"Common 4-State Normalized Entropy $J_{\mathrm{norm}}$", "A. Action-Space Motion Entropy (100D, K=4)"),
        ("median_dispersion", "Median Spatial Dispersion S(T)", "B. Final Spatial Dispersion Across Landscapes (100D)"),
    ]):
        ax = axes[idx_m]
        for j, (algo, col) in enumerate(zip(algos, colors)):
            vals = [float(d100[(d100["function"] == fn) & (d100["algorithm"] == algo)][col_name].iloc[0]) for fn in funcs]
            ax.bar(x + (j - (len(algos) - 1) / 2) * w, vals, width=w, color=col, label=algo, edgecolor="#222222", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels([fn_labels[f] for f in funcs])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylim(0, 1.05)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=7, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.92], w_pad=2.2)
    _save(fig, "fig_r2_03_diversity_fair")


def fig04_cd_diagrams() -> None:
    f_math = json.loads((STATS / "exp05a_friedman.json").read_text(encoding="utf-8"))
    f_cec = json.loads((STATS / "exp08_cec2011_friedman.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 11.8))
    _draw_cd_panel(axes[0], f_math["30d"]["median_based"], "A. Mathematical Suite 30D (30 functions, K=15, N=20)")
    _draw_cd_panel(axes[1], f_math["300d"]["median_based"], "B. Mathematical Suite 300D (30 functions, K=15, N=20)")
    _draw_cd_panel(axes[2], f_cec["median_based"], "C. Fixed-T20 CEC2011 Real-World Suite (22 problems, K=16, N=30)")
    fig.tight_layout(h_pad=1.6)
    _save(fig, "fig_r2_04_cd_math_and_cec2011")


def fig05_scaling_controls() -> None:
    df7 = pd.read_csv(STATS / "exp07_scaling_stats.csv")
    df5b = pd.read_csv(STATS / "exp05b_summary.csv").sort_values("friedman_rank_median")
    algos_plot = ["HPPSO", "Sep-CMA-ES", "SHADE", "HCLPSO", "APSO", "PSO"]
    styles = {
        "HPPSO": (OKABE_ITO["blue"], "-", "o", 2.6),
        "Sep-CMA-ES": (OKABE_ITO["black"], "--", "s", 2.0),
        "SHADE": (OKABE_ITO["vermilion"], "-.", "^", 2.0),
        "HCLPSO": (OKABE_ITO["green"], "-", "D", 1.8),
        "APSO": (OKABE_ITO["orange"], ":", "v", 1.8),
        "PSO": (OKABE_ITO["grey"], ":", "x", 1.5),
    }
    dims = [30, 100, 300, 600]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.0))
    for ax, (reg, title) in zip(
        axes[:2],
        [
            ("EXP-07a_FixedN100_LinearB", r"A. Fixed $n=100$, Linear $B=1000d$"),
            ("EXP-07b_FixedN100_FixedB300k", r"B. Fixed $n=100$, Fixed $B=300\mathrm{k}$ (Effort Held Equal)"),
        ],
    ):
        sub = df7[df7["regime"] == reg]
        for algo in algos_plot:
            sa = sub[sub["algorithm"] == algo].sort_values("dimension")
            col, ls, mk, lw = styles[algo]
            ax.plot(range(len(dims)), sa["friedman_rank"], color=col, ls=ls, marker=mk, lw=lw, label=algo, markersize=6)
        ax.set_xticks(range(len(dims)))
        ax.set_xticklabels([f"{d}D" for d in dims])
        ax.invert_yaxis()
        ax.set_ylim(8.2, 0.8)
        ax.set_ylabel("Mean Friedman Rank (Lower = Better)")
        ax.set_title(title)
        ax.grid(alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.35, 0.0), ncol=6, frameon=False)

    # Panel C: EXP-05b 1000D ranks
    cols_c = [OKABE_ITO["blue"] if a == "HPPSO" else (OKABE_ITO["black"] if a == "Sep-CMA-ES" else OKABE_ITO["sky"]) for a in df5b["algorithm"]]
    axes[2].barh(df5b["algorithm"], df5b["friedman_rank_median"], color=cols_c, edgecolor="#222222", lw=0.6)
    axes[2].invert_yaxis()
    axes[2].set_xlim(0, 9.2)
    axes[2].set_xlabel("Mean Friedman Rank (Lower = Better)")
    axes[2].set_title(r"C. 1000D Suite (4 Landscape Classes, $B=10^6$)")
    for y, (_, r) in enumerate(df5b.iterrows()):
        axes[2].text(r["friedman_rank_median"] + 0.15, y, f"{r['friedman_rank_median']:.2f}", va="center", fontsize=8.5,
                     fontweight="bold" if r["algorithm"] == "HPPSO" else "normal")
    axes[2].grid(axis="x", alpha=0.25)

    fig.tight_layout(rect=[0, 0.08, 1, 1], w_pad=2.0)
    _save(fig, "fig_r2_05_scaling_controls")


def fig06_multi_instance_and_shift() -> None:
    m6a = pd.read_csv(STATS / "exp06a_multi_instance_stats.csv").copy()
    m6a["algo_pair"] = m6a["algorithm"].replace({"CMA-ES": "CMA-ES / Sep-CMA-ES", "Sep-CMA-ES": "CMA-ES / Sep-CMA-ES"})
    e6b = pd.read_csv(P2 / "exp06b_shift_diagnostic" / "exp06b_runs.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.1))
    # Panel A: 5-instance rank mean +/- SD at 30D and 300D
    d300 = m6a[m6a["dimension"] == 300].sort_values("rank_mean")
    algos_order = list(d300["algo_pair"])
    y = np.arange(len(algos_order))
    h = 0.35
    d30 = m6a[m6a["dimension"] == 30].set_index("algo_pair").loc[algos_order]
    d300_i = d300.set_index("algo_pair")
    axes[0].barh(y - h / 2, d30["rank_mean"], xerr=d30["rank_sd"], height=h, color=OKABE_ITO["sky"], edgecolor="#222222", lw=0.5, capsize=3, label="30D (5 instances)")
    axes[0].barh(y + h / 2, d300_i["rank_mean"], xerr=d300_i["rank_sd"], height=h, color=OKABE_ITO["blue"], edgecolor="#222222", lw=0.5, capsize=3, label="300D (5 instances)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(algos_order)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean Rank Across 30 Functions (Mean +/- SD over 5 Instances)")
    axes[0].set_title("A. Multi-Instance Rank Stability (EXP-06a)", pad=26)
    axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2)
    axes[0].grid(axis="x", alpha=0.25)

    # Panel B: 100D Sphere FixedBoxShift vs JointShift
    sph = e6b[e6b["function"] == "f1_sphere"].groupby(["shift_mode", "algorithm"], as_index=False)["best_score"].median()
    algos_b = ["Sep-CMA-ES", "SHADE", "HPPSO", "HCLPSO", "PSO", "GWO", "PSO-Acc2"]
    xb = np.arange(len(algos_b))
    wb = 0.36
    for j, (mode, col) in enumerate([("JointShift", OKABE_ITO["green"]), ("FixedBoxShift", OKABE_ITO["vermilion"])]):
        vals = [max(1e-12, float(sph[(sph["shift_mode"] == mode) & (sph["algorithm"] == a)]["best_score"].iloc[0])) for a in algos_b]
        axes[1].bar(xb + (j - 0.5) * wb, vals, width=wb, color=col, edgecolor="#222222", lw=0.5, label=mode)
    axes[1].set_yscale("log")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(algos_b, rotation=20, ha="right")
    axes[1].set_ylabel("Median 100D Sphere Error (log scale)")
    axes[1].set_title("B. Interior Shift Diagnostic: Origin Bias on GWO (EXP-06b)", pad=26)
    axes[1].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout(w_pad=2.5)
    _save(fig, "fig_r2_06_multi_instance_and_shift")


def fig07_nn_cv_and_tuning() -> None:
    n11 = pd.read_csv(STATS / "exp11_nn_summary.csv")
    t4n = pd.read_csv(STATS / "exp04_nn_stats.csv").groupby(["algorithm", "friedman_rank_overall"], as_index=False).first().sort_values("friedman_rank_overall")
    t4c = pd.read_csv(STATS / "exp04_cec2011_stats.csv").sort_values("friedman_rank")

    # Hand-tuned collision-free offsets (dx_pt, dy_pt, ha, va) in display points
    offsets = {
        "MAGD": (0, 8, "center", "bottom"),
        "Adam": (7, 4, "left", "bottom"),
        "HPPSO": (0, -10, "center", "top"),
        "HCLPSO": (-8, 6, "right", "bottom"),
        "HPPSO-Default": (7, -6, "left", "top"),
        "GWO": (8, 3, "left", "bottom"),
        "PSO": (-8, 5, "right", "bottom"),
        "GA-MPC": (-14, -5, "right", "top"),
        "PSO-m": (-10, 8, "right", "bottom"),
        "PSO-RIW": (12, -2, "left", "center"),
        "PSO-Acc2": (8, -8, "left", "top"),
        "SHADE": (8, 6, "left", "bottom"),
        "Sep-CMA-ES": (0, -10, "center", "top"),
        "CSA-Orig": (-8, 5, "right", "bottom"),
        "CSA-Mod": (2, -10, "center", "top"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2))
    # Panel A: Clf vs Reg rank scatter across K=15 NN arms
    for _, r in n11.iterrows():
        a = r["algorithm"]
        is_gf = a not in ("Adam", "MAGD")
        col = OKABE_ITO["blue"] if "HPPSO" in a else (OKABE_ITO["vermilion"] if not is_gf else OKABE_ITO["green"])
        mk = "*" if "HPPSO" in a else ("^" if not is_gf else "o")
        sz = 150 if "HPPSO" in a else 75
        axes[0].scatter(r["friedman_rank_clf"], r["friedman_rank_reg"], c=col, marker=mk, s=sz, edgecolors="#222222", linewidths=0.6, zorder=4)
        dx, dy, ha, va = offsets.get(a, (6, 4, "left", "bottom"))
        axes[0].annotate(
            a,
            xy=(r["friedman_rank_clf"], r["friedman_rank_reg"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.0,
            fontweight="bold" if "HPPSO" in a else "normal",
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.55) if max(abs(dx), abs(dy)) >= 11 else None,
        )
    # Legend proxies
    axes[0].scatter([], [], c=OKABE_ITO["blue"], marker="*", s=130, edgecolors="#222222", label="HPPSO variants")
    axes[0].scatter([], [], c=OKABE_ITO["green"], marker="o", s=70, edgecolors="#222222", label="Gradient-free comparators")
    axes[0].scatter([], [], c=OKABE_ITO["vermilion"], marker="^", s=70, edgecolors="#222222", label="Gradient-based")
    axes[0].plot([1, 15], [1, 15], ls="--", color="#888888", lw=0.9)
    axes[0].set_xlim(0.6, 15.8)
    axes[0].set_ylim(0.8, 15.6)
    axes[0].set_xlabel("Classification Rank (10 Datasets, Macro-F1)")
    axes[0].set_ylabel("Regression Rank (10 Datasets, RMSE)")
    axes[0].set_title("A. Repeated-CV NN Performance Across Tasks (EXP-11)", pad=26)
    axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3)
    axes[0].grid(alpha=0.25)

    # Panel B: EXP-04 Matched-Budget Fair Tuning (NN + CEC2011 normalized rank)
    y1 = np.arange(len(t4n))
    cols_nn = [OKABE_ITO["vermilion"] if "Adam" in a else (OKABE_ITO["blue"] if "HPPSO" in a else OKABE_ITO["green"]) for a in t4n["algorithm"]]
    axes[1].barh(y1, t4n["friedman_rank_overall"], color=cols_nn, height=0.55, edgecolor="#222222", lw=0.6)
    y2 = np.arange(len(t4c)) + len(t4n) + 1.0
    cols_cec = [OKABE_ITO["blue"] if "HPPSO" in a else OKABE_ITO["orange"] for a in t4c["algorithm"]]
    axes[1].barh(y2, t4c["friedman_rank"], color=cols_cec, height=0.55, edgecolor="#222222", lw=0.6)
    axes[1].axhline(len(t4n) + 0.0, color="#444444", ls="--", lw=0.9)
    yticks = list(y1) + list(y2)
    ylabels = [f"NN: {a}" for a in t4n["algorithm"]] + [f"CEC: {a}" for a in t4c["algorithm"]]
    axes[1].set_yticks(yticks)
    axes[1].set_yticklabels(ylabels)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 5.5)
    axes[1].set_xlabel("Out-of-Sample Friedman Mean Rank (Lower = Better)")
    axes[1].set_title("B. Matched-Budget Inner-CV / Disjoint Tuning (EXP-04)", pad=26)
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout(w_pad=2.4)
    _save(fig, "fig_r2_07_nn_cv_and_tuning")


def fig08_nn_wallclock() -> None:
    ckpt = pd.read_csv(STATS / "exp12_nn_wallclock_checkpoints.csv")
    ov = pd.read_csv(STATS / "exp12_nn_wallclock_stats.csv").sort_values("friedman_rank_overall")

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))
    # Panel A: GD Win Rate vs Final HPPSO across 25%..100% wall-clock time
    sub_all = ckpt[ckpt["task"] == "Overall"]
    line_styles = {
        "Adam-Tuned-WallMatched": (OKABE_ITO["vermilion"], "-", "o", "Adam-Tuned"),
        "MAGD-WallMatched": (OKABE_ITO["orange"], "--", "s", "MAGD"),
        "Adam-Default-WallMatched": (OKABE_ITO["green"], "-.", "^", "Adam-Default"),
        "PSO-WallMatched": (OKABE_ITO["grey"], ":", "x", "PSO"),
    }
    for algo, (col, ls, mk, short_lbl) in line_styles.items():
        sa = sub_all[sub_all["algorithm"] == algo].sort_values("fraction")
        axes[0].plot(sa["fraction"] * 100.0, sa["win_rate"] * 100.0, color=col, ls=ls, marker=mk, lw=2.1, markersize=6, label=short_lbl)
    axes[0].axhline(50.0, color="#333333", ls="--", lw=0.9, label="50% Parity")
    axes[0].set_xticks([25, 50, 75, 100])
    axes[0].set_ylim(0, 96)
    axes[0].set_xlabel("Fraction of HPPSO Wall-Clock Runtime (%)")
    axes[0].set_ylabel("Splits Beating Final HPPSO Test Score (%)")
    axes[0].set_title("A. Wall-Clock Trajectory Against Final HPPSO (EXP-12)", pad=34)
    axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3)
    axes[0].grid(alpha=0.25)

    # Panel B: Friedman Ranks at Equal Wall-Clock Time
    x = np.arange(len(ov))
    w = 0.26
    axes[1].bar(x - w, ov["friedman_rank_overall"], width=w, color=OKABE_ITO["black"], label="Overall (20 ds)")
    axes[1].bar(x, ov["friedman_rank_clf"], width=w, color=OKABE_ITO["vermilion"], label="Classification (10 ds)")
    axes[1].bar(x + w, ov["friedman_rank_reg"], width=w, color=OKABE_ITO["blue"], label="Regression (10 ds)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([a.replace("-WallMatched", "\n(Wall)") for a in ov["algorithm"]], fontsize=8)
    axes[1].set_ylim(0, 4.8)
    axes[1].set_ylabel("Friedman Mean Rank at Equal Wall Time (Lower = Better)")
    axes[1].set_title("B. Wall-Clock-Matched Performance Breakdown", pad=34)
    axes[1].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig_r2_08_nn_wallclock")


def fig09_t18_t20_audit() -> None:
    df = pd.read_csv(STATS / "exp08_t18_vs_t20.csv").sort_values("t20_median")
    df["ratio"] = df["t20_median"] / np.maximum(1.0, df["t18_median"])

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.1))
    cols = [OKABE_ITO["blue"] if "HPPSO" in a else OKABE_ITO["green"] for a in df["algorithm"]]
    axes[0].barh(df["algorithm"], df["ratio"], color=cols, edgecolor="#222222", lw=0.6)
    axes[0].axvline(1.0, color=OKABE_ITO["vermilion"], ls="--", lw=1.2, label="1.0 (Identical T18 == T20 bug)")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Median Cost Ratio (Fixed T20 / T18)")
    axes[0].set_title("A. Fixed-T20 Valve-Point Loading Impact Across K=16 Arms", pad=26)
    axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=1)
    axes[0].grid(axis="x", alpha=0.25)

    # Panel B: T18 vs Fixed T20 medians on log scale
    y = np.arange(len(df))
    axes[1].scatter(df["t18_median"], y, color=OKABE_ITO["sky"], marker="o", s=55, edgecolors="#222222", lw=0.5, label="T18 (Hydro-Thermal Case 1)", zorder=3)
    axes[1].scatter(df["t20_median"], y, color=OKABE_ITO["vermilion"], marker="D", s=50, edgecolors="#222222", lw=0.5, label="Fixed T20 (Case 3 w/ Valve-Point)", zorder=4)
    for yi, (_, r) in enumerate(df.iterrows()):
        axes[1].plot([r["t18_median"], r["t20_median"]], [yi, yi], color="#777777", lw=0.8, zorder=1)
    axes[1].set_xscale("log")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Median Objective Cost (log scale)")
    axes[1].set_title("B. Empirical Separation Between T18 and Fixed T20 (N=30)", pad=26)
    axes[1].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2)
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout(w_pad=1.6)
    _save(fig, "fig_r2_09_t18_t20_audit")


def main() -> None:
    fig01_mechanistic_controls()
    fig02_factorial_sensitivity()
    fig03_diversity_fair()
    fig04_cd_diagrams()
    fig05_scaling_controls()
    fig06_multi_instance_and_shift()
    fig07_nn_cv_and_tuning()
    fig08_nn_wallclock()
    fig09_t18_t20_audit()
    print(f"Generated 9 publication figures (PDF + 300-DPI PNG) in {FIGS}")


if __name__ == "__main__":
    main()
