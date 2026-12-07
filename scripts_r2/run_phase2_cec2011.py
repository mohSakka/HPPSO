"""Phase 2 runner: Power-corrected CEC2011 (EXP-08, N=30, fixed T20) and fair tuning (EXP-04)."""

from __future__ import annotations

import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from hppso.benchmarks.cec2011_r2 import load_cec2011_problem_r2, verify_t18_t19_t20_parity
from hppso.experiments.runners_r2 import ALL_COMPARATORS_CEC2011, run_paired_trial

ROOT = Path(__file__).resolve().parents[1]
SUITE_TAG = "cec2011_r2"
POP_SIZE = 200
BUDGET = 200_000
EVAL_SEEDS = list(range(30))
TUNE_PROBLEMS = (2, 7, 15, 21)
TUNE_SEEDS = (100, 101, 102)

HPPSO_CEC2011_TUNED = dict(
    socialism_threshold=0.2,
    alpha_curio=0.03,
    eta=0.1,
    lam=0.4,
    stagnation_threshold=5,
)
HPPSO_DEFAULT = dict(
    socialism_threshold=0.5,
    alpha_curio=0.05,
    eta=0.001,
    lam=0.4,
    stagnation_threshold=10,
)


def build_tuning_grids() -> dict[str, list[tuple[str, dict]]]:
    """16 deterministic candidate configurations for each of HPPSO, PSO, SHADE, HCLPSO."""
    hppso_list = [
        ("cfg_00_default", HPPSO_DEFAULT),
        ("cfg_01_prior_cec2011", HPPSO_CEC2011_TUNED),
        ("cfg_02", dict(socialism_threshold=0.3, alpha_curio=0.05, eta=0.01, lam=0.4, stagnation_threshold=10)),
        ("cfg_03", dict(socialism_threshold=0.4, alpha_curio=0.03, eta=0.03, lam=0.4, stagnation_threshold=5)),
        ("cfg_04", dict(socialism_threshold=0.5, alpha_curio=0.05, eta=0.01, lam=0.6, stagnation_threshold=10)),
        ("cfg_05", dict(socialism_threshold=0.5, alpha_curio=0.10, eta=0.001, lam=0.4, stagnation_threshold=10)),
        ("cfg_06", dict(socialism_threshold=0.2, alpha_curio=0.05, eta=0.001, lam=0.4, stagnation_threshold=10)),
        ("cfg_07", dict(socialism_threshold=0.2, alpha_curio=0.05, eta=0.01, lam=0.2, stagnation_threshold=5)),
        ("cfg_08", dict(socialism_threshold=0.8, alpha_curio=0.03, eta=0.001, lam=0.2, stagnation_threshold=20)),
        ("cfg_09", dict(socialism_threshold=0.5, alpha_curio=0.01, eta=0.0003, lam=0.7, stagnation_threshold=20)),
        ("cfg_10", dict(socialism_threshold=0.3, alpha_curio=0.08, eta=0.003, lam=0.5, stagnation_threshold=10)),
        ("cfg_11", dict(socialism_threshold=0.6, alpha_curio=0.05, eta=0.03, lam=0.3, stagnation_threshold=15)),
        ("cfg_12", dict(socialism_threshold=0.2, alpha_curio=0.10, eta=0.05, lam=0.6, stagnation_threshold=5)),
        ("cfg_13", dict(socialism_threshold=0.7, alpha_curio=0.02, eta=0.001, lam=0.4, stagnation_threshold=15)),
        ("cfg_14", dict(socialism_threshold=0.4, alpha_curio=0.05, eta=0.001, lam=0.7, stagnation_threshold=10)),
        ("cfg_15", dict(socialism_threshold=0.5, alpha_curio=0.03, eta=0.1, lam=0.2, stagnation_threshold=20)),
    ]

    pso_list = []
    idx = 0
    for w in (0.4, 0.65, 0.729, 0.8):
        for c1, c2 in ((1.0, 1.0), (1.49445, 1.49445), (1.7, 1.7), (2.0, 2.0)):
            pso_list.append((f"cfg_{idx:02d}", dict(w=w, c1=c1, c2=c2, mutation_rate=0.0)))
            idx += 1

    shade_list = []
    idx = 0
    for H in (10, 50, 100, 200):
        for p_best_frac in (0.05, 0.10, 0.15, 0.20):
            shade_list.append((f"cfg_{idx:02d}", dict(H=H, p_best_frac=p_best_frac)))
            idx += 1

    hclpso_list = []
    idx = 0
    for explore_ratio in (0.25, 0.375, 0.50, 0.625):
        for refresh_gap in (3, 5, 7, 10):
            hclpso_list.append((f"cfg_{idx:02d}", dict(explore_ratio=explore_ratio, refresh_gap=refresh_gap)))
            idx += 1

    return {
        "HPPSO": hppso_list,
        "PSO": pso_list,
        "SHADE": shade_list,
        "HCLPSO": hclpso_list,
    }


def _run_block_worker(task: dict) -> str:
    """Execute all seeds for one (problem_num, arm_label) checkpoint block."""
    for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_key] = "1"

    ckpt = Path(task["checkpoint"])
    if ckpt.exists():
        return f"SKIP {ckpt.name}"

    pnum = int(task["problem_num"])
    pname = f"T{pnum}"
    obj_fn, batch_fn, dim, lb, ub = load_cec2011_problem_r2(pnum, return_batch=True)

    rows = []
    for seed in task["seeds"]:
        row = run_paired_trial(
            suite_tag=SUITE_TAG,
            problem_name=pname,
            obj_func=obj_fn,
            dim=dim,
            lb=lb,
            ub=ub,
            pop_size=POP_SIZE,
            budget=BUDGET,
            seed=int(seed),
            algo_name=task["base_algo"],
            algo_kwargs=task.get("algo_kwargs"),
            algo_seed_label=task.get("seed_label"),
            allow_nonfinite=True,
            batch_func=batch_fn,
        )
        row["algorithm"] = task["arm_label"]
        row["problem_num"] = pnum
        if "config_name" in task:
            row["config_name"] = task["config_name"]
        rows.append(row)

    df = pd.DataFrame(rows)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt.with_name(ckpt.name + f".{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, ckpt)
    return f"DONE {ckpt.name} ({len(df)} rows, median={df['best_score'].median():.4g}, t={df['elapsed_seconds'].sum():.1f}s)"


def run_smoke(workers: int) -> None:
    print("=== CEC2011 T18/T19/T20 Parity Check ===")
    parity = verify_t18_t19_t20_parity()
    print(json.dumps(parity, indent=2))
    assert parity["max_rel_err_t18"] < 1e-10
    assert parity["max_rel_err_t19"] < 1e-10
    assert parity["max_abs_diff_t18_t20"] > 1e3

    smoke_dir = ROOT / "results_r2" / "phase2" / "_smoke_cec2011"
    smoke_algos = ("HPPSO", "HCLPSO", "APSO", "CMA-ES", "GA-MPC")
    tasks = []
    for pnum in range(1, 23):
        for algo in smoke_algos:
            ckpt = smoke_dir / f"T{pnum}_{algo}.csv"
            kwargs = HPPSO_CEC2011_TUNED if algo == "HPPSO" else None
            tasks.append(
                dict(
                    problem_num=pnum,
                    arm_label=algo,
                    base_algo=algo,
                    algo_kwargs=kwargs,
                    seeds=[0],
                    checkpoint=str(ckpt),
                )
            )

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_run_block_worker, t) for t in tasks]
        for fut in as_completed(futs):
            print(fut.result(), flush=True)
    wall = time.perf_counter() - t0

    dfs = [pd.read_csv(smoke_dir / f"T{p}_{a}.csv") for p in range(1, 23) for a in smoke_algos]
    df = pd.concat(dfs, ignore_index=True)
    total_cpu_1seed_5alg = float(df["elapsed_seconds"].sum())
    per_problem_mean = df.groupby("problem_num")["elapsed_seconds"].mean()
    print("\n--- Per-problem mean 1-seed time (s) across 5 smoke algos ---")
    for pnum, sec in per_problem_mean.items():
        print(f"  T{pnum:02d}: {sec:.2f} s")

    # Estimate EXP-08 (16 arms * 30 seeds) + EXP-04 (tuning 768 + eval 4*22*30=2640 runs)
    est_exp08_cpu = (total_cpu_1seed_5alg / len(smoke_algos)) * 16 * 30
    est_exp04_eval_cpu = (total_cpu_1seed_5alg / len(smoke_algos)) * 4 * 30
    tune_1seed = float(df[df["problem_num"].isin(TUNE_PROBLEMS)]["elapsed_seconds"].sum()) / len(smoke_algos)
    est_exp04_tune_cpu = tune_1seed * 4 * 16 * 3
    total_est_wall_h = (est_exp08_cpu + est_exp04_eval_cpu + est_exp04_tune_cpu) / max(1, workers) / 3600.0
    print(f"\nSmoke wall ({workers}w): {wall:.1f}s | 5-algo 1-seed sum: {total_cpu_1seed_5alg:.1f}s")
    print(f"Extrapolated EXP-08 + EXP-04 total wall time ({workers} workers): {total_est_wall_h:.2f} hours")


def run_exp08(workers: int) -> None:
    out_dir = ROOT / "results_r2" / "phase2" / "exp08_cec2011"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for pnum in range(1, 23):
        for algo in ALL_COMPARATORS_CEC2011:
            kwargs = HPPSO_CEC2011_TUNED if algo == "HPPSO" else None
            ckpt = ckpt_dir / f"T{pnum:02d}__{algo.replace(' ', '_')}.csv"
            tasks.append(
                dict(
                    problem_num=pnum,
                    arm_label=algo,
                    base_algo=algo,
                    algo_kwargs=kwargs,
                    seeds=EVAL_SEEDS,
                    checkpoint=str(ckpt),
                )
            )

    pending = [t for t in tasks if not Path(t["checkpoint"]).exists()]
    print(f"EXP-08 CEC2011: {len(tasks)} blocks total, {len(pending)} pending (workers={workers})", flush=True)
    t0 = time.perf_counter()
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_block_worker, t) for t in pending]
            done = 0
            for fut in as_completed(futs):
                done += 1
                msg = fut.result()
                el = time.perf_counter() - t0
                eta = el * (len(pending) - done) / done
                print(f"  [{done}/{len(pending)} | el={el/60:.1f}m | eta={eta/60:.1f}m] {msg}", flush=True)

    df = pd.concat([pd.read_csv(t["checkpoint"]) for t in tasks], ignore_index=True)
    df.sort_values(["problem_num", "algorithm", "seed"], inplace=True)
    df.to_csv(out_dir / "exp08_cec2011_runs.csv", index=False)

    summary = (
        df.groupby(["problem_num", "problem", "dimension", "algorithm"], as_index=False)
        .agg(
            n_runs=("best_score", "count"),
            mean=("best_score", "mean"),
            std=("best_score", "std"),
            median=("best_score", "median"),
            q25=("best_score", lambda s: np.quantile(s, 0.25)),
            q75=("best_score", lambda s: np.quantile(s, 0.75)),
            min=("best_score", "min"),
            max=("best_score", "max"),
            mean_seconds=("elapsed_seconds", "mean"),
        )
    )
    summary.to_csv(out_dir / "exp08_cec2011_summary.csv", index=False)
    print(f"EXP-08 complete in {time.perf_counter() - t0:.1f}s -> {out_dir / 'exp08_cec2011_runs.csv'} ({len(df)} rows)")


def run_exp04(workers: int) -> None:
    out_dir = ROOT / "results_r2" / "phase2" / "exp04_cec2011_tuning"
    ckpt_tune = out_dir / "checkpoints_tune"
    ckpt_eval = out_dir / "checkpoints_eval"
    ckpt_tune.mkdir(parents=True, exist_ok=True)
    ckpt_eval.mkdir(parents=True, exist_ok=True)

    grids = build_tuning_grids()
    tune_tasks = []
    for algo, cfg_list in grids.items():
        for cfg_name, cfg_params in cfg_list:
            for pnum in TUNE_PROBLEMS:
                ckpt = ckpt_tune / f"T{pnum:02d}__{algo}__{cfg_name}.csv"
                tune_tasks.append(
                    dict(
                        problem_num=pnum,
                        arm_label=f"{algo}__{cfg_name}",
                        base_algo=algo,
                        algo_kwargs=cfg_params,
                        seed_label=f"{algo}__tune__{cfg_name}",
                        config_name=cfg_name,
                        seeds=list(TUNE_SEEDS),
                        checkpoint=str(ckpt),
                    )
                )

    pending_tune = [t for t in tune_tasks if not Path(t["checkpoint"]).exists()]
    print(f"EXP-04 CEC2011 tuning: {len(tune_tasks)} blocks total, {len(pending_tune)} pending", flush=True)
    if pending_tune:
        t0_t = time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_block_worker, t) for t in pending_tune]
            done = 0
            for fut in as_completed(futs):
                done += 1
                msg = fut.result()
                el = time.perf_counter() - t0_t
                eta = el * (len(pending_tune) - done) / done
                print(f"  [tune {done}/{len(pending_tune)} | el={el/60:.1f}m | eta={eta/60:.1f}m] {msg}", flush=True)

    tune_df = pd.concat([pd.read_csv(t["checkpoint"]) for t in tune_tasks], ignore_index=True)
    tune_df.to_csv(out_dir / "exp04_cec2011_tune_runs.csv", index=False)

    # Select best config per algorithm using mean rank of medians across TUNE_PROBLEMS on disjoint TUNE_SEEDS
    tune_df["base_algo"] = tune_df["algorithm"].str.split("__").str[0]
    winners = {}
    selection_rows = []
    for algo, cfg_list in grids.items():
        sub = tune_df[tune_df["base_algo"] == algo]
        med = sub.groupby(["problem_num", "config_name"], as_index=False)["best_score"].median()
        ranks_by_cfg = {name: [] for name, _ in cfg_list}
        for pnum in TUNE_PROBLEMS:
            p_sub = med[med["problem_num"] == pnum].set_index("config_name")["best_score"]
            ordered_scores = [float(p_sub[name]) for name, _ in cfg_list]
            r = rankdata(ordered_scores, method="average")
            for (name, _), rk in zip(cfg_list, r):
                ranks_by_cfg[name].append(float(rk))
        mean_ranks = {name: float(np.mean(vals)) for name, vals in ranks_by_cfg.items()}
        best_name = min(mean_ranks, key=mean_ranks.get)
        best_params = dict(cfg_list)[best_name]
        winners[algo] = dict(config_name=best_name, mean_rank=mean_ranks[best_name], params=best_params)
        for name, _ in cfg_list:
            selection_rows.append(
                dict(
                    algorithm=algo,
                    config_name=name,
                    mean_rank=mean_ranks[name],
                    selected=(name == best_name),
                    params_json=json.dumps(dict(cfg_list)[name], sort_keys=True),
                )
            )

    (out_dir / "exp04_cec2011_selected.json").write_text(json.dumps(winners, indent=2), encoding="utf-8")
    pd.DataFrame(selection_rows).to_csv(out_dir / "exp04_cec2011_tuning_ranks.csv", index=False)
    print("EXP-04 CEC2011 selected configs:", json.dumps(winners, indent=2), flush=True)

    # Evaluate selected out-of-sample winners on all 22 problems over seeds 0..29
    eval_tasks = []
    for pnum in range(1, 23):
        for algo, info in winners.items():
            arm_label = f"{algo}-FairTuned"
            ckpt = ckpt_eval / f"T{pnum:02d}__{arm_label}.csv"
            eval_tasks.append(
                dict(
                    problem_num=pnum,
                    arm_label=arm_label,
                    base_algo=algo,
                    algo_kwargs=info["params"],
                    seed_label=arm_label,
                    config_name=info["config_name"],
                    seeds=EVAL_SEEDS,
                    checkpoint=str(ckpt),
                )
            )

    pending_eval = [t for t in eval_tasks if not Path(t["checkpoint"]).exists()]
    print(f"EXP-04 CEC2011 out-of-sample eval: {len(eval_tasks)} blocks, {len(pending_eval)} pending", flush=True)
    if pending_eval:
        t0_e = time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_block_worker, t) for t in pending_eval]
            done = 0
            for fut in as_completed(futs):
                done += 1
                msg = fut.result()
                el = time.perf_counter() - t0_e
                eta = el * (len(pending_eval) - done) / done
                print(f"  [eval {done}/{len(pending_eval)} | el={el/60:.1f}m | eta={eta/60:.1f}m] {msg}", flush=True)

    eval_df = pd.concat([pd.read_csv(t["checkpoint"]) for t in eval_tasks], ignore_index=True)
    eval_df.sort_values(["problem_num", "algorithm", "seed"], inplace=True)
    eval_df.to_csv(out_dir / "exp04_cec2011_eval_runs.csv", index=False)
    print(f"EXP-04 CEC2011 complete -> {out_dir / 'exp04_cec2011_eval_runs.csv'} ({len(eval_df)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--exp", choices=("exp08", "exp04", "all"), default="all")
    args = parser.parse_args()

    if args.smoke:
        run_smoke(args.workers)
        return
    if args.exp in ("exp08", "all"):
        run_exp08(args.workers)
    if args.exp in ("exp04", "all"):
        run_exp04(args.workers)


if __name__ == "__main__":
    main()
