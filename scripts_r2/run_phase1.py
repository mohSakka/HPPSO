"""Phase 1 runner for EXP-01, EXP-02, EXP-03, EXP-09, EXP-10 (R2-C1, C2, C3, C9, C10, C11)."""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from experiments.trait_functions import trait_suite
from hppso.algorithms.diversity_r2 import DIVERSITY_ALGORITHMS, run_diversity_trial
from hppso.algorithms.mechanistic_controls import (
    build_exp01_specs,
    build_exp02_specs,
    build_exp03_specs,
    run_control_arm,
)
from hppso.utils.factorial_r2 import analyze_factorial_table
from hppso.utils.stats_r2 import all_pairs_exact_wilcoxon, paired_summary_against_ref

ROOT = Path(__file__).resolve().parents[1]

ABLATION_FUNCTIONS = (
    "f1_sphere",
    "f10_levy",
    "f13_michalewicz",
    "f26_rotated_griewank",
    "f7_ackley",
    "f22_rotated_ellipsoid",
    "f4_rosenbrock",
    "f25_composition",
    "f28_schwefel_1_2",
    "f29_rotated_schaffer_f7",
)

DIVERSITY_FUNCTIONS = (
    "f1_sphere",
    "f22_rotated_ellipsoid",
    "f13_michalewicz",
    "f25_composition",
)


def _atomic_json_write(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)


def _run_control_job(exp_id: str, fn: str, seed: int, out_dir: str) -> list[dict]:
    ckpt = Path(out_dir) / "checkpoints" / exp_id / fn / f"seed_{seed:03d}.json"
    if ckpt.exists():
        return json.loads(ckpt.read_text(encoding="utf-8"))

    problem = trait_suite(100, 42)[fn]
    if exp_id == "EXP-01":
        specs = build_exp01_specs()
    elif exp_id == "EXP-02":
        specs = build_exp02_specs()
    elif exp_id == "EXP-03":
        specs = build_exp03_specs()
    else:
        raise ValueError(exp_id)

    rows = []
    if exp_id != "EXP-03":
        for spec in specs:
            res = run_control_arm(problem, spec, seed=seed, pop_size=50, budget=60_000, suite_tag=exp_id)
            res.pop("per_iter_fire_rates", None)
            rows.append(res)
    else:
        # Run WorsePbest before RandomMatchedPbest for each backbone so fire rates pair exactly
        rates_by_backbone: dict[str, list[float]] = {}
        ordered = sorted(specs, key=lambda s: 1 if s.openness_rule == "random_matched" else 0)
        for spec in ordered:
            backbone = "HPPSO" if spec.name.startswith("HPPSO_") else "PSOAcc2"
            matched = rates_by_backbone[backbone] if spec.openness_rule == "random_matched" else None
            res = run_control_arm(
                problem, spec, seed=seed, pop_size=50, budget=60_000, suite_tag=exp_id,
                matched_fire_rates=matched,
            )
            rates = res.pop("per_iter_fire_rates", None)
            if rates is not None and spec.openness_rule == "worse" and spec.openness_target == "pbest":
                rates_by_backbone[backbone] = rates
            rows.append(res)

    _atomic_json_write(ckpt, rows)
    return rows


def _run_diversity_job(dim: int, fn: str, seed: int, out_dir: str) -> list[dict]:
    ckpt = Path(out_dir) / "checkpoints" / "EXP-10" / f"{dim}d_{fn}" / f"seed_{seed:03d}.json"
    if ckpt.exists():
        return json.loads(ckpt.read_text(encoding="utf-8"))

    problem = trait_suite(dim, 42)[fn]
    pop_size = 30 if dim == 30 else 50
    budget = 30_000 if dim == 30 else 60_000
    rows = []
    for algo in DIVERSITY_ALGORITHMS:
        rows.extend(run_diversity_trial(problem, algo, seed=seed, pop_size=pop_size, budget=budget, suite_tag="EXP-10"))
    _atomic_json_write(ckpt, rows)
    return rows


def _summarize_controls(runs_df: pd.DataFrame, ref_by_group: list[tuple[str, str, list[str]]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = (
        runs_df.groupby(["function", "algorithm"], as_index=False)
        .agg(
            n=("best_score", "size"),
            mean=("best_score", "mean"),
            std=("best_score", "std"),
            median=("best_score", "median"),
            q25=("best_score", lambda x: float(np.quantile(x, 0.25))),
            q75=("best_score", lambda x: float(np.quantile(x, 0.75))),
            mean_fire_rate=("realized_fire_rate", "mean"),
            mean_resets=("reset_events", "mean"),
        )
    )

    paired_frames = []
    for group_name, ref_algo, arms in ref_by_group:
        for fn, grp in runs_df[runs_df["algorithm"].isin(arms)].groupby("function"):
            piv = grp.pivot(index="seed", columns="algorithm", values="best_score").sort_index()
            scores_dict = {a: piv[a].to_numpy() for a in arms if a in piv.columns}
            if ref_algo in scores_dict:
                df_ref = paired_summary_against_ref(scores_dict, ref_algo, n_boot=3000, seed=2026)
                df_ref.insert(0, "function", fn)
                df_ref.insert(0, "comparison_group", group_name)
                paired_frames.append(df_ref)
    paired_df = pd.concat(paired_frames, ignore_index=True) if paired_frames else pd.DataFrame()
    return summary, paired_df


def _reanalyze_archive_factorial(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    arch_dir = ROOT / "paper_results/ablation/08_full_factorial"
    plan = json.loads((arch_dir / "plan.json").read_text(encoding="utf-8"))
    variant_to_mask = {v: int(m) for m, v in plan["protocol"]["factorial"].items()}
    runs = pd.read_csv(arch_dir / "runs.csv")
    runs = runs[runs["variant"].isin(variant_to_mask)].copy()
    runs["mask"] = runs["variant"].map(variant_to_mask)
    per_fn, pooled = analyze_factorial_table(runs, arm_prefix=None)
    per_fn.insert(0, "study", "archive_08_full_factorial")
    pooled.insert(0, "study", "archive_08_full_factorial")
    return per_fn, pooled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--smoke", action="store_true", help="1-seed, 2-function timed smoke run")
    parser.add_argument("--output", type=Path, default=ROOT / "results_r2/phase1")
    args = parser.parse_args()

    out_dir = args.output
    if args.smoke:
        out_dir = out_dir / "_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    funcs_ablation = ("f1_sphere", "f13_michalewicz") if args.smoke else ABLATION_FUNCTIONS
    funcs_div = ("f1_sphere", "f13_michalewicz") if args.smoke else DIVERSITY_FUNCTIONS
    seeds_20 = [0] if args.smoke else list(range(20))
    seeds_30 = [0] if args.smoke else list(range(30))

    t0 = time.perf_counter()
    jobs = []
    for fn in funcs_ablation:
        for s in seeds_20:
            jobs.append(("control", "EXP-01", fn, s))
            jobs.append(("control", "EXP-02", fn, s))
        for s in seeds_30:
            jobs.append(("control", "EXP-03", fn, s))
    for dim in (30, 100):
        for fn in funcs_div:
            for s in seeds_20:
                jobs.append(("diversity", dim, fn, s))

    print(f"Launching {len(jobs)} Phase 1 jobs across {args.workers} workers (smoke={args.smoke})...", flush=True)
    exp_rows: dict[str, list[dict]] = {"EXP-01": [], "EXP-02": [], "EXP-03": [], "EXP-10": []}

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        future_map = {}
        for kind, a, fn, s in jobs:
            if kind == "control":
                fut = pool.submit(_run_control_job, a, fn, s, str(out_dir))
                future_map[fut] = a
            else:
                fut = pool.submit(_run_diversity_job, a, fn, s, str(out_dir))
                future_map[fut] = "EXP-10"

        done = 0
        for fut in as_completed(future_map):
            key = future_map[fut]
            exp_rows[key].extend(fut.result())
            done += 1
            if done % 50 == 0 or done == len(jobs):
                elapsed = time.perf_counter() - t0
                print(f"  [{done}/{len(jobs)}] elapsed={elapsed:.1f}s", flush=True)

    # Save EXP-01 + EXP-09 factorial analyses
    df1 = pd.DataFrame(exp_rows["EXP-01"]).sort_values(["function", "algorithm", "seed"])
    df1.to_csv(out_dir / "exp01_runs.csv", index=False)
    s1, p1 = _summarize_controls(
        df1,
        [
            ("accel_vs_PSO_Acc4", "PSO_Acc4", ["PSO_Acc4", "PSO_Acc2", "PSO_Conf_Ind_Acc2", "PSO_Conf_Uniform_Acc2", "HPPSO_Acc2", "HPPSO_Acc4"]),
            ("accel_vs_PSO_Acc2", "PSO_Acc2", ["PSO_Acc2", "PSO_Conf_Ind_Acc2", "PSO_Conf_Uniform_Acc2", "HPPSO_Acc2", "HPPSO_Acc4"]),
        ],
    )
    s1.to_csv(out_dir / "exp01_summary.csv", index=False)
    p1.to_csv(out_dir / "exp01_paired.csv", index=False)

    # Save EXP-02
    df2 = pd.DataFrame(exp_rows["EXP-02"]).sort_values(["function", "algorithm", "seed"])
    df2.to_csv(out_dir / "exp02_runs.csv", index=False)
    s2, p2 = _summarize_controls(
        df2,
        [
            ("inertia_Acc4", "PSO_Agg_Ind_Persist_Acc4", ["PSO_w065_Acc4", "PSO_Agg_Ind_Persist_Acc4", "PSO_Agg_Shared_Persist_Acc4", "PSO_Agg_Ind_PerIter_Acc4", "PSO_RIW_Acc4"]),
            ("inertia_Acc2", "PSO_Agg_Ind_Persist_Acc2", ["PSO_w065_Acc2", "PSO_Agg_Ind_Persist_Acc2", "PSO_Agg_Shared_Persist_Acc2", "PSO_Agg_Ind_PerIter_Acc2", "PSO_RIW_Acc2"]),
            ("mutation_vs_Curio", "Mut_Curio_Ind", ["Mut_None", "Mut_Curio_Ind", "Mut_Coord_Fixed025", "Mut_Coord_SharedIter", "Mut_Particle_MatchedScale", "Mut_PSOm_Orig"]),
        ],
    )
    s2.to_csv(out_dir / "exp02_summary.csv", index=False)
    p2.to_csv(out_dir / "exp02_paired.csv", index=False)

    # Save EXP-03
    df3 = pd.DataFrame(exp_rows["EXP-03"]).sort_values(["function", "algorithm", "seed"])
    df3.to_csv(out_dir / "exp03_runs.csv", index=False)
    s3, p3 = _summarize_controls(
        df3,
        [
            ("openness_PSOAcc2", "PSOAcc2_WorsePbest", [f"PSOAcc2_{r}" for r in ("NoOpen", "WorsePbest", "BetterPbest", "AnyPbest", "RandomHalfPbest", "RandomMatchedPbest", "WorseCurrent")]),
            ("openness_HPPSO", "HPPSO_WorsePbest", [f"HPPSO_{r}" for r in ("NoOpen", "WorsePbest", "BetterPbest", "AnyPbest", "RandomHalfPbest", "RandomMatchedPbest", "WorseCurrent")]),
        ],
    )
    s3.to_csv(out_dir / "exp03_summary.csv", index=False)
    p3.to_csv(out_dir / "exp03_paired.csv", index=False)

    # EXP-09: Shift-invariant factorial sensitivity on archive + decoupled T2 & T4 (skip decoupled on smoke if <2 seeds)
    fn_frames, pool_frames = _reanalyze_archive_factorial(out_dir)
    fn_all, pool_all = [fn_frames], [pool_frames]
    if len(seeds_20) >= 2:
        for study_name, prefix in (("exp01_decoupled_T2", "Fact_T2_m"), ("exp01_decoupled_T4", "Fact_T4_m")):
            sub = df1[df1["algorithm"].str.startswith(prefix)].copy()
            f_df, pl_df = analyze_factorial_table(sub, arm_prefix=prefix)
            f_df.insert(0, "study", study_name)
            pl_df.insert(0, "study", study_name)
            fn_all.append(f_df)
            pool_all.append(pl_df)
    pd.concat(fn_all, ignore_index=True).to_csv(out_dir / "exp09_factorial_per_function.csv", index=False)
    pd.concat(pool_all, ignore_index=True).to_csv(out_dir / "exp09_factorial_pooled.csv", index=False)

    # Save EXP-10 diversity
    df10 = pd.DataFrame(exp_rows["EXP-10"]).sort_values(["dimension", "function", "algorithm", "seed", "evaluations"])
    df10.to_csv(out_dir / "exp10_diversity_trajectories.csv", index=False)
    s10 = (
        df10.groupby(["dimension", "function", "algorithm", "evaluations"], as_index=False)
        .agg(
            n=("best_score", "size"),
            median_score=("best_score", "median"),
            median_dispersion=("dispersion", "median"),
            median_pairwise=("pairwise_dist", "median"),
            median_step=("step_dist", "median"),
            median_legacy_H=("legacy_H", "median"),
            median_legacy_J_norm=("legacy_J_norm", "median"),
            median_legacy_GS=("legacy_GS", "median"),
            median_legacy_GS_norm=("legacy_GS_norm", "median"),
            median_common4_H=("common4_H", "median"),
            median_common4_J_norm=("common4_J_norm", "median"),
            median_common4_GS=("common4_GS", "median"),
            median_common4_GS_norm=("common4_GS_norm", "median"),
        )
    )
    s10.to_csv(out_dir / "exp10_diversity_summary.csv", index=False)

    total_time = time.perf_counter() - t0
    manifest = {
        "smoke": args.smoke,
        "workers": args.workers,
        "total_wall_seconds": total_time,
        "counts": {
            "EXP-01": len(df1),
            "EXP-02": len(df2),
            "EXP-03": len(df3),
            "EXP-10_rows": len(df10),
        },
    }
    _atomic_json_write(out_dir / "phase1_manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
