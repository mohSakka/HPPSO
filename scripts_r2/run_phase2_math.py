"""Phase 2 runner: Mathematical K=15, high-D, multi-instance, shift, scaling & diversity addendum."""

from __future__ import annotations

import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from experiments.trait_batch import BatchFunction
from experiments.trait_functions import trait_suite
from hppso.algorithms._pso_bounds import reflect_bounds, velocity_limit
from hppso.algorithms.apso import _fuzzy_memberships
from hppso.algorithms.diversity_r2 import classify_common4_states, entropy_and_gini_simpson
from hppso.benchmarks.additional import AdditionalProblem
from hppso.benchmarks.batch_eval_r2 import make_batch_evaluator
from hppso.benchmarks.classical import BenchmarkFunctions, DEFAULT_BOUNDS, FUNCTION_NAMES
from hppso.benchmarks.suite import BENCHMARK_NAMES, build_benchmark_suite
from hppso.experiments.runners_r2 import ALL_COMPARATORS_MATH, run_paired_trial
from hppso.utils.seeding import algorithm_rng, shared_initial_population

ROOT = Path(__file__).resolve().parents[1]

EXP05A_SEEDS = list(range(20))
EXP05B_SEEDS = list(range(12))
EXP05B_STRATIFIED_4 = (
    "f1_sphere",
    "f17_bent_cigar",
    "f6_rastrigin",
    "f25_composition",
)
EXP05B_ALGOS = (
    "HPPSO",
    "PSO",
    "PSO-Acc2",
    "APSO",
    "HCLPSO",
    "RCI-PSO",
    "SHADE",
    "Sep-CMA-ES",
)
EXP06A_INSTANCES = (101, 102, 103, 104, 105)
EXP06A_SEEDS = list(range(10))
EXP06A_COMMON_ALGOS = ("HPPSO", "PSO", "PSO-Acc2", "PSO-m", "PSO-RIW", "HCLPSO", "APSO", "SHADE", "GWO")

EXP06B_FUNCS = ("f1_sphere", "f6_rastrigin", "f7_ackley", "f10_levy", "f23_rotated_rastrigin")
EXP06B_ALGOS = ("HPPSO", "PSO", "PSO-Acc2", "HCLPSO", "SHADE", "GWO", "Sep-CMA-ES")

EXP07_ALGOS = ("HPPSO", "PSO", "PSO-Acc2", "PSO-m", "PSO-RIW", "HCLPSO", "APSO", "SHADE", "Sep-CMA-ES")
EXP07_STRATIFIED_15 = (
    "f1_sphere",
    "f3_zakharov",
    "f4_rosenbrock",
    "f17_bent_cigar",
    "f18_discus",
    "f6_rastrigin",
    "f7_ackley",
    "f10_levy",
    "f11_schwefel_2_26",
    "f13_michalewicz",
    "f21_expanded_schaffer_f6",
    "f22_rotated_ellipsoid",
    "f23_rotated_rastrigin",
    "f25_composition",
    "f30_composition_multimodal",
)

EXP10_LANDSCAPES = ("f1_sphere", "f22_rotated_ellipsoid", "f13_michalewicz", "f25_composition")


@lru_cache(maxsize=64)
def _cached_suite(dim: int, instance_seed: int) -> dict[str, dict]:
    st = np.random.get_state()
    try:
        np.random.seed(int(instance_seed) + int(dim))
        probs = build_benchmark_suite(dim, michalewicz_dimension=None, additional_seed=int(instance_seed))
        return {p["name"]: p for p in probs}
    finally:
        np.random.set_state(st)


def _build_shift_pair_problem(func_name: str, dim: int, shift_mode: str, instance_seed: int = 2026) -> dict:
    """Build either JointShift (x in [L+o, U+o]) or FixedBoxShift (x in [L, U]) with shared interior shift o."""
    rng = np.random.default_rng(np.random.SeedSequence([instance_seed, 602, sum(ord(c) for c in func_name), dim]))
    if func_name in DEFAULT_BOUNDS:
        lo, hi = DEFAULT_BOUNDS[func_name]
        lb_base = np.full(dim, float(lo), dtype=np.float64)
        ub_base = np.full(dim, float(hi), dtype=np.float64)
        mid = 0.5 * (lb_base + ub_base)
        half = 0.5 * (ub_base - lb_base)
        # Keep interior shift within 35% of domain radius so optimum stays strictly inside [L, U]
        shift_vec = mid + rng.uniform(-0.35, 0.35, size=dim) * half
        bench = BenchmarkFunctions(dim, lb_base, ub_base, random_shift=False, fixed_shift_vector=shift_vec)
        fn = getattr(bench, func_name)
        bounds = (bench.lower_bound.copy(), bench.upper_bound.copy()) if shift_mode == "JointShift" else (lb_base, ub_base)
        return dict(name=func_name, function=fn, dimension=dim, bounds=bounds)

    # f23_rotated_rastrigin
    lo, hi = -5.12, 5.12
    lb_base = np.full(dim, lo, dtype=np.float64)
    ub_base = np.full(dim, hi, dtype=np.float64)
    shift_vec = rng.uniform(-0.35 * 5.12, 0.35 * 5.12, size=dim)
    perms = np.stack([rng.permutation(dim) for _ in range(3)])
    signs = rng.choice([-1.0, 1.0], size=(3, dim))
    centers = np.zeros((3, dim), dtype=np.float64)
    prob = AdditionalProblem(
        name=func_name,
        dimension=dim,
        shift=shift_vec,
        permutations=perms,
        signs=signs,
        center_offsets=centers,
    )
    bounds = prob.bounds if shift_mode == "JointShift" else (lb_base, ub_base)
    return dict(name=func_name, function=prob, dimension=dim, bounds=bounds)


def _run_math_block(task: dict) -> str:
    for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_key] = "1"

    ckpt = Path(task["checkpoint"])
    if ckpt.exists():
        return f"SKIP {ckpt.name}"

    exp_name = task["exp"]
    dim = int(task["dimension"])
    func_name = task["function"]
    algo = task["algorithm"]
    pop = int(task["population"])
    budget = int(task["budget"])
    instance_seed = int(task["instance_seed"])
    shift_mode = task.get("shift_mode", "JointShift")

    if exp_name == "exp06b":
        prob = _build_shift_pair_problem(func_name, dim, shift_mode=shift_mode, instance_seed=instance_seed)
    else:
        prob = _cached_suite(dim, instance_seed)[func_name]

    lb, ub = prob["bounds"]
    batch_fn = make_batch_evaluator(prob)
    rows = []
    for seed in task["seeds"]:
        row = run_paired_trial(
            suite_tag=task["suite_tag"],
            problem_name=func_name,
            obj_func=prob["function"],
            dim=dim,
            lb=lb,
            ub=ub,
            pop_size=pop,
            budget=budget,
            seed=int(seed),
            algo_name=algo,
            batch_func=batch_fn,
        )
        row["exp"] = exp_name
        row["function"] = func_name
        row["instance_seed"] = instance_seed
        row["shift_mode"] = shift_mode
        rows.append(row)

    df = pd.DataFrame(rows)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt.with_name(ckpt.name + f".{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, ckpt)
    return f"DONE {ckpt.name} (med={df['best_score'].median():.4g}, t={df['elapsed_seconds'].sum():.1f}s)"


def _dispatch_tasks(tasks: list[dict], workers: int, label: str) -> pd.DataFrame:
    pending = [t for t in tasks if not Path(t["checkpoint"]).exists()]
    print(f"{label}: {len(tasks)} blocks total, {len(pending)} pending (workers={workers})", flush=True)
    t0 = time.perf_counter()
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_math_block, t) for t in pending]
            done = 0
            for fut in as_completed(futs):
                done += 1
                msg = fut.result()
                if done % 10 == 0 or done == len(pending) or len(pending) <= 50:
                    el = time.perf_counter() - t0
                    eta = el * (len(pending) - done) / done
                    print(f"  [{label} {done}/{len(pending)} | el={el/60:.1f}m | eta={eta/60:.1f}m] {msg}", flush=True)
    df = pd.concat([pd.read_csv(t["checkpoint"]) for t in tasks], ignore_index=True)
    print(f"{label} finished in {time.perf_counter() - t0:.1f}s -> {len(df)} rows", flush=True)
    return df


def run_smoke(workers: int) -> None:
    smoke_dir = ROOT / "results_r2" / "phase2" / "_smoke_math"
    probe_funcs = ("f1_sphere", "f9_weierstrass", "f22_rotated_ellipsoid", "f30_composition_multimodal")
    probe_algos = ("HPPSO", "HCLPSO", "APSO", "RCI-PSO", "SHADE", "Sep-CMA-ES")
    dims_cfg = [
        (30, 30, 30_000, "CMA-ES"),
        (300, 90, 300_000, "Sep-CMA-ES"),
        (600, 180, 600_000, "Sep-CMA-ES"),
        (1000, 300, 1_000_000, "Sep-CMA-ES"),
    ]
    tasks = []
    for dim, pop, budget, cma_arm in dims_cfg:
        for fn in probe_funcs:
            for algo in probe_algos:
                arm = cma_arm if algo == "Sep-CMA-ES" else algo
                tasks.append(
                    dict(
                        exp="smoke_math",
                        suite_tag=f"smoke_math_{dim}d",
                        dimension=dim,
                        function=fn,
                        algorithm=arm,
                        population=pop,
                        budget=budget,
                        instance_seed=42,
                        seeds=[0],
                        checkpoint=str(smoke_dir / f"{dim}d_{fn}_{arm}.csv"),
                    )
                )
    df = _dispatch_tasks(tasks, workers, "SMOKE_MATH")
    for dim, grp in df.groupby("dimension"):
        mean_1run = float(grp["elapsed_seconds"].mean())
        print(f"  {dim:4d}D: mean 1-run across 4 probe funcs & 6 algos = {mean_1run:.2f}s")

    # Estimates across 30 funcs (adjusted for 1 expensive f9 + 29 typical: average across 4 probes is conservative)
    t30 = float(df[df["dimension"] == 30]["elapsed_seconds"].mean())
    t300 = float(df[df["dimension"] == 300]["elapsed_seconds"].mean())
    t600 = float(df[df["dimension"] == 600]["elapsed_seconds"].mean())
    t1000 = float(df[df["dimension"] == 1000]["elapsed_seconds"].mean())
    exp05a_h = (30 * 15 * 20 * (t30 + t300)) / workers / 3600.0
    exp05b_h = (30 * 10 * 20 * (t600 + t1000)) / workers / 3600.0
    exp06a_h = (30 * 5 * 10 * 10 * (t30 + t300)) / workers / 3600.0
    # EXP-07 uses n=100 across 30, 100, 300, 600
    exp07_full_h = (30 * 9 * 20 * (t30 * 1.1 + t300 * 0.5 + t300 + t600)) / workers / 3600.0
    exp07_15_h = exp07_full_h * 0.5
    print(f"Estimated wall-clock ({workers} workers):")
    print(f"  EXP-05a (30D+300D, 15 algos, N=20):     {exp05a_h:.2f} h")
    print(f"  EXP-05b (600D+1000D, 10 algos, N=20):   {exp05b_h:.2f} h")
    print(f"  EXP-06a (30D+300D, 5 inst, 10 algos):   {exp06a_h:.2f} h")
    print(f"  EXP-07 (all 30 vs 15 stratified funcs): {exp07_full_h:.2f} h vs {exp07_15_h:.2f} h")


def run_exp05a(workers: int) -> None:
    out_dir = ROOT / "results_r2" / "phase2" / "exp05a_math_30_300d"
    tasks = []
    for dim, pop, budget, cma_arm in ((30, 30, 30_000, "CMA-ES"), (300, 90, 300_000, "Sep-CMA-ES")):
        algos = tuple(ALL_COMPARATORS_MATH) + (cma_arm,)
        for fn in BENCHMARK_NAMES:
            for algo in algos:
                tasks.append(
                    dict(
                        exp="exp05a",
                        suite_tag=f"exp05_d{dim}_inst42",
                        dimension=dim,
                        function=fn,
                        algorithm=algo,
                        population=pop,
                        budget=budget,
                        instance_seed=42,
                        seeds=EXP05A_SEEDS,
                        checkpoint=str(out_dir / "checkpoints" / f"{dim}d__{fn}__{algo}.csv"),
                    )
                )
    df = _dispatch_tasks(tasks, workers, "EXP-05a")
    df.sort_values(["dimension", "function", "algorithm", "seed"], inplace=True)
    df.to_csv(out_dir / "exp05a_runs.csv", index=False)


def run_exp05b(workers: int, full_30: bool = False) -> None:
    # 600D is already covered across 15 stratified functions in EXP-07a/b; focus EXP-05b strictly on 1000D.
    funcs = list(BENCHMARK_NAMES) if full_30 else list(EXP05B_STRATIFIED_4)
    seeds = EXP05A_SEEDS if full_30 else EXP05B_SEEDS
    cfg_dir = ROOT / "configs_r2"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "exp05b_functions.json").write_text(
        json.dumps(
            dict(
                subset="full_30" if full_30 else "stratified_4_1000d",
                functions=funcs,
                dimensions=[1000],
                algorithms=list(EXP05B_ALGOS),
                populations={"1000": 300},
                budgets={"1000": 1_000_000},
                seeds=seeds,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    out_dir = ROOT / "results_r2" / "phase2" / "exp05b_math_600_1000d"
    # Dispatch slowest functions/algorithms first so heavy composition/adaptive blocks do not straggle at the tail.
    fn_order = list(reversed(funcs)) if not full_30 else funcs
    tasks = []
    for dim, pop, budget in ((1000, 300, 1_000_000),):
        for fn in fn_order:
            for algo in EXP05B_ALGOS:
                tasks.append(
                    dict(
                        exp="exp05b",
                        suite_tag=f"exp05_d{dim}_inst42",
                        dimension=dim,
                        function=fn,
                        algorithm=algo,
                        population=pop,
                        budget=budget,
                        instance_seed=42,
                        seeds=seeds,
                        checkpoint=str(out_dir / "checkpoints" / f"{dim}d__{fn}__{algo}.csv"),
                    )
                )
    df = _dispatch_tasks(tasks, workers, "EXP-05b")
    df.sort_values(["dimension", "function", "algorithm", "seed"], inplace=True)
    df.to_csv(out_dir / "exp05b_runs.csv", index=False)


def run_exp06a(workers: int) -> None:
    out_dir = ROOT / "results_r2" / "phase2" / "exp06a_multi_instance"
    tasks = []
    for inst in EXP06A_INSTANCES:
        for dim, pop, budget, cma_arm in ((30, 30, 30_000, "CMA-ES"), (300, 90, 300_000, "Sep-CMA-ES")):
            algos = EXP06A_COMMON_ALGOS + (cma_arm,)
            for fn in BENCHMARK_NAMES:
                for algo in algos:
                    tasks.append(
                        dict(
                            exp="exp06a",
                            suite_tag=f"exp06a_d{dim}_inst{inst}",
                            dimension=dim,
                            function=fn,
                            algorithm=algo,
                            population=pop,
                            budget=budget,
                            instance_seed=inst,
                            seeds=EXP06A_SEEDS,
                            checkpoint=str(out_dir / "checkpoints" / f"inst{inst}__{dim}d__{fn}__{algo}.csv"),
                        )
                    )
    df = _dispatch_tasks(tasks, workers, "EXP-06a")
    df.sort_values(["dimension", "instance_seed", "function", "algorithm", "seed"], inplace=True)
    df.to_csv(out_dir / "exp06a_runs.csv", index=False)


def run_exp06b(workers: int) -> None:
    out_dir = ROOT / "results_r2" / "phase2" / "exp06b_shift_diagnostic"
    tasks = []
    for shift_mode in ("JointShift", "FixedBoxShift"):
        for fn in EXP06B_FUNCS:
            for algo in EXP06B_ALGOS:
                tasks.append(
                    dict(
                        exp="exp06b",
                        suite_tag=f"exp06b_{shift_mode}_d100",
                        dimension=100,
                        function=fn,
                        algorithm=algo,
                        population=50,
                        budget=60_000,
                        instance_seed=2026,
                        shift_mode=shift_mode,
                        seeds=EXP05A_SEEDS,
                        checkpoint=str(out_dir / "checkpoints" / f"{shift_mode}__{fn}__{algo}.csv"),
                    )
                )
    df = _dispatch_tasks(tasks, workers, "EXP-06b")
    df.sort_values(["shift_mode", "function", "algorithm", "seed"], inplace=True)
    df.to_csv(out_dir / "exp06b_runs.csv", index=False)


def run_exp07(workers: int, full_30: bool = False) -> None:
    funcs = list(BENCHMARK_NAMES) if full_30 else list(EXP07_STRATIFIED_15)
    cfg_dir = ROOT / "configs_r2"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "exp07_functions.json").write_text(
        json.dumps(
            dict(
                subset="full_30" if full_30 else "stratified_15",
                functions=funcs,
                dimensions=[30, 100, 300, 600],
                algorithms=list(EXP07_ALGOS),
                population=100,
                seeds=EXP05A_SEEDS,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    out_dir = ROOT / "results_r2" / "phase2" / "exp07_scaling_controls"
    tasks_a = []
    tasks_b = []
    for dim in (30, 100, 300, 600):
        for fn in funcs:
            for algo in EXP07_ALGOS:
                tasks_a.append(
                    dict(
                        exp="exp07a_fixed_n",
                        suite_tag=f"exp07_d{dim}_inst42",
                        dimension=dim,
                        function=fn,
                        algorithm=algo,
                        population=100,
                        budget=1000 * dim,
                        instance_seed=42,
                        seeds=EXP05A_SEEDS,
                        checkpoint=str(out_dir / "checkpoints_a" / f"{dim}d__{fn}__{algo}.csv"),
                    )
                )
                tasks_b.append(
                    dict(
                        exp="exp07b_fixed_nb",
                        suite_tag=f"exp07_d{dim}_inst42",
                        dimension=dim,
                        function=fn,
                        algorithm=algo,
                        population=100,
                        budget=300_000,
                        instance_seed=42,
                        seeds=EXP05A_SEEDS,
                        checkpoint=str(out_dir / "checkpoints_b" / f"{dim}d__{fn}__{algo}.csv"),
                    )
                )

    df_a = _dispatch_tasks(tasks_a, workers, "EXP-07a")
    df_a.sort_values(["dimension", "function", "algorithm", "seed"], inplace=True)
    df_a.to_csv(out_dir / "exp07a_fixed_n_runs.csv", index=False)

    df_b = _dispatch_tasks(tasks_b, workers, "EXP-07b")
    df_b.sort_values(["dimension", "function", "algorithm", "seed"], inplace=True)
    df_b.to_csv(out_dir / "exp07b_fixed_nb_runs.csv", index=False)


def _run_diversity_hclpso_apso_trial(problem: dict, algo_name: str, seed: int, pop_size: int, budget: int) -> list[dict]:
    """Run common4 + normalized diversity logging for HCLPSO or APSO sharing X0 with phase1_div."""
    name = problem["name"]
    batch_fn = BatchFunction(problem)
    lb = np.asarray(problem["bounds"][0], dtype=np.float64)
    ub = np.asarray(problem["bounds"][1], dtype=np.float64)
    width = ub - lb
    dim = lb.size
    v_lim = velocity_limit(lb, ub)

    X0, x0_sha = shared_initial_population("EXP-10", name, seed, pop_size, lb, ub)
    X = X0.copy()
    V = np.zeros((pop_size, dim), dtype=np.float64)
    rng = algorithm_rng("EXP-10", name, seed, algo_name, 0)

    scores = batch_fn(X)
    eval_count = pop_size
    pbests = X.copy()
    pbest_scores = scores.copy()
    best_idx = int(np.argmin(pbest_scores))
    gbest = pbests[best_idx].copy()
    gbest_score = float(pbest_scores[best_idx])

    gens = max(1, budget // pop_size)
    sample_gens = set(
        np.unique(
            np.r_[1, np.geomspace(1, gens, min(40, gens)).astype(int), np.linspace(1, gens, min(40, gens)).astype(int)]
        ).tolist()
    )

    if algo_name == "HCLPSO":
        n1 = max(2, int(np.floor(0.375 * pop_size)))
        n2 = pop_size - n1
        t_idx = np.arange(pop_size, dtype=np.float64) / max(1, pop_size - 1)
        pc = 0.25 * (np.exp(10.0 * t_idx) - 1.0) / (np.exp(10.0) - 1.0)
        stag = np.zeros(pop_size, dtype=int)
        exemplars = np.empty((pop_size, dim), dtype=int)

        def assign_ex(i: int):
            pool_sz = n1 if i < n1 else pop_size
            mask = rng.random(dim) < pc[i]
            ex = np.full(dim, i, dtype=int)
            k = int(np.sum(mask))
            if k > 0:
                c1 = rng.integers(0, pool_sz - 1, size=k)
                c1 += c1 >= i
                c2 = rng.integers(0, pool_sz - 2, size=k)
                c2 += c2 >= np.minimum(i, c1)
                c2 += c2 >= np.maximum(i, c1)
                ex[mask] = np.where(pbest_scores[c1] <= pbest_scores[c2], c1, c2)
            if np.all(ex == i):
                rd = int(rng.integers(0, dim))
                pr = int(rng.integers(0, pool_sz - 1))
                ex[rd] = pr + (1 if pr >= i else 0)
            exemplars[i] = ex

        for i in range(pop_size):
            assign_ex(i)
    else:  # APSO
        c1, c2 = 2.0, 2.0
        state = 0
        cycle = {0: (0, 1, 3, 2), 1: (1, 2, 0, 3), 2: (2, 3, 0, 1), 3: (3, 0, 1, 2)}

    dim_idx = np.arange(dim)[None, :]
    records = []
    gen = 0
    while eval_count < budget:
        gen += 1
        frac = min(1.0, eval_count / float(budget))
        x_prev = X.copy()
        v_prev = V.copy()

        if algo_name == "HCLPSO":
            w = 0.99 - 0.79 * frac
            for i in range(pop_size):
                if stag[i] >= 5:
                    assign_ex(i)
                    stag[i] = 0
            pbest_ex = pbests[exemplars, dim_idx]
            u_in = w * V
            u_cg = np.zeros_like(X)
            u_sc = np.zeros_like(X)
            u_cg[:n1] = (3.0 - 1.5 * frac) * rng.random((n1, dim)) * (pbest_ex[:n1] - X[:n1])
            u_cg[n1:] = (2.5 - 2.0 * frac) * rng.random((n2, dim)) * (pbest_ex[n1:] - X[n1:])
            u_sc[n1:] = (0.5 + 2.0 * frac) * rng.random((n2, dim)) * (gbest - X[n1:])
            V = np.clip(u_in + u_cg + u_sc, -v_lim, v_lim)
            X = X + V
            reflect_bounds(X, V, lb, ub)
            take = min(pop_size, budget - eval_count)
            new_scores = batch_fn(X[:take])
            eval_count += take
            scores[:take] = new_scores
            improved = new_scores < pbest_scores[:take]
            pbest_scores[:take][improved] = new_scores[improved]
            pbests[:take][improved] = X[:take][improved]
            stag[:take] = np.where(improved, 0, stag[:take] + 1)
            cand = int(np.argmin(pbest_scores))
            if float(pbest_scores[cand]) < gbest_score:
                gbest_score = float(pbest_scores[cand])
                gbest = pbests[cand].copy()
        else:  # APSO
            sq = np.sum(X * X, axis=1, keepdims=True)
            d2 = np.maximum(0.0, sq + sq.T - 2.0 * (X @ X.T))
            np.fill_diagonal(d2, 0.0)
            d_mean = np.sum(np.sqrt(d2), axis=1) / max(1, pop_size - 1)
            g_idx = int(np.argmin(scores))
            d_min, d_max = float(d_mean.min()), float(d_mean.max())
            f_val = 0.0 if d_max <= d_min else float(np.clip((d_mean[g_idx] - d_min) / (d_max - d_min), 0.0, 1.0))
            mus = _fuzzy_memberships(f_val)
            for cand_s in cycle[state]:
                if mus[cand_s] > 0.0:
                    state = cand_s
                    break
            w = 1.0 / (1.0 + 1.5 * np.exp(-2.6 * f_val))
            d1, d2_s = float(rng.uniform(0.05, 0.1)), float(rng.uniform(0.05, 0.1))
            if state == 0:
                c1 += d1; c2 -= d2_s
            elif state == 1:
                c1 += 0.5 * d1; c2 -= 0.5 * d2_s
            elif state == 2:
                c1 += 0.5 * d1; c2 += 0.5 * d2_s
            else:
                c1 -= d1; c2 += d2_s
            c1 = float(np.clip(c1, 1.5, 2.5))
            c2 = float(np.clip(c2, 1.5, 2.5))
            tot = c1 + c2
            if tot > 4.0:
                c1 *= 4.0 / tot; c2 *= 4.0 / tot
            elif tot < 3.0:
                c1 *= 3.0 / tot; c2 *= 3.0 / tot
            u_in = w * V
            u_cg = c1 * rng.random((pop_size, dim)) * (pbests - X)
            u_sc = c2 * rng.random((pop_size, dim)) * (gbest - X)
            V = np.clip(u_in + u_cg + u_sc, -v_lim, v_lim)
            X = X + V
            reflect_bounds(X, V, lb, ub)
            take = min(pop_size, budget - eval_count)
            new_scores = batch_fn(X[:take])
            eval_count += take
            scores[:take] = new_scores
            improved = new_scores < pbest_scores[:take]
            pbest_scores[:take][improved] = new_scores[improved]
            pbests[:take][improved] = X[:take][improved]
            cand = int(np.argmin(pbest_scores))
            if float(pbest_scores[cand]) < gbest_score:
                gbest_score = float(pbest_scores[cand])
                gbest = pbests[cand].copy()
            if state == 2 and eval_count < budget:
                sig = 1.0 - 0.9 * frac
                els = gbest.copy()
                kd = int(rng.integers(0, dim))
                els[kd] = float(np.clip(els[kd] + width[kd] * float(rng.normal(0.0, sig)), lb[kd], ub[kd]))
                s_els = float(batch_fn(els[None, :])[0])
                eval_count += 1
                if s_els < gbest_score:
                    gbest_score = s_els
                    gbest = els
                else:
                    wi = int(np.argmax(scores))
                    if s_els < scores[wi]:
                        X[wi] = els; scores[wi] = s_els

        if gen in sample_gens or eval_count >= budget:
            z = (X - lb) / width
            centered = z - z.mean(axis=0, keepdims=True)
            dispersion = float(np.sqrt(np.mean(centered**2)))
            pairwise = float(pdist(z).mean() / np.sqrt(dim))
            step_dist = float(np.linalg.norm((X - x_prev) / width, axis=1).mean() / np.sqrt(dim))

            delta_z = (X - x_prev) / width
            cats4 = classify_common4_states(delta_z, v_prev / width, (pbests - x_prev) / width, (gbest[None, :] - x_prev) / width)
            counts4 = np.bincount(cats4, minlength=4)
            c4 = entropy_and_gini_simpson(counts4, 4)
            records.append(
                dict(
                    function=name,
                    dimension=int(dim),
                    algorithm=algo_name,
                    seed=int(seed),
                    generation=int(gen),
                    evaluations=int(eval_count),
                    best_score=float(gbest_score),
                    x0_sha256=x0_sha,
                    dispersion=dispersion,
                    pairwise_dist=pairwise,
                    step_dist=step_dist,
                    common4_H=c4["H"],
                    common4_GS=c4["GS"],
                    common4_J_norm=c4["J_norm"],
                    common4_GS_norm=c4["GS_norm"],
                )
            )
    return records


def _exp10_worker(task: dict) -> str:
    for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_key] = "1"
    ckpt = Path(task["checkpoint"])
    if ckpt.exists():
        return f"SKIP {ckpt.name}"
    prob = trait_suite(int(task["dimension"]), 42)[task["function"]]
    rows = []
    for seed in EXP05A_SEEDS:
        rows.extend(
            _run_diversity_hclpso_apso_trial(
                prob, task["algorithm"], seed=seed, pop_size=int(task["population"]), budget=int(task["budget"])
            )
        )
    df = pd.DataFrame(rows)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt.with_name(ckpt.name + f".{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, ckpt)
    return f"DONE {ckpt.name} ({len(df)} rows)"


def run_exp10_addendum(workers: int) -> None:
    out_dir = ROOT / "results_r2" / "phase2" / "exp10_diversity_addendum"
    tasks = []
    for dim, pop, budget in ((30, 30, 30_000), (100, 50, 60_000)):
        for fn in EXP10_LANDSCAPES:
            for algo in ("HCLPSO", "APSO"):
                tasks.append(
                    dict(
                        dimension=dim,
                        function=fn,
                        algorithm=algo,
                        population=pop,
                        budget=budget,
                        checkpoint=str(out_dir / "checkpoints" / f"{dim}d__{fn}__{algo}.csv"),
                    )
                )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_exp10_worker, t) for t in tasks]
        for fut in as_completed(futs):
            print("EXP-10 add:", fut.result(), flush=True)

    df = pd.concat([pd.read_csv(t["checkpoint"]) for t in tasks], ignore_index=True)
    # Match approximate checkpoint grids (use last / interpolated bins or exact gen-aligned summary)
    summary = (
        df.groupby(["dimension", "function", "algorithm", "evaluations"], as_index=False)
        .agg(
            n=("best_score", "count"),
            median_score=("best_score", "median"),
            median_dispersion=("dispersion", "median"),
            median_pairwise=("pairwise_dist", "median"),
            median_step=("step_dist", "median"),
            median_common4_H=("common4_H", "median"),
            median_common4_J_norm=("common4_J_norm", "median"),
            median_common4_GS=("common4_GS", "median"),
            median_common4_GS_norm=("common4_GS_norm", "median"),
        )
    )
    summary.to_csv(out_dir / "exp10_diversity_addendum_summary.csv", index=False)
    # Also save final-generation rows cleanly
    final_rows = df.sort_values("evaluations").groupby(["dimension", "function", "algorithm", "seed"], as_index=False).tail(1)
    final_rows.to_csv(out_dir / "exp10_diversity_addendum_final.csv", index=False)
    print(f"EXP-10 addendum complete -> {out_dir / 'exp10_diversity_addendum_summary.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--exp",
        nargs="+",
        choices=("exp05a", "exp05b", "exp06a", "exp06b", "exp07", "exp10_add", "all"),
        default=["all"],
    )
    parser.add_argument("--exp07-full30", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        run_smoke(args.workers)
        return

    exps = set(args.exp)
    run_all = "all" in exps
    if run_all or "exp06b" in exps:
        run_exp06b(args.workers)
    if run_all or "exp10_add" in exps:
        run_exp10_addendum(args.workers)
    if run_all or "exp05a" in exps:
        run_exp05a(args.workers)
    if run_all or "exp07" in exps:
        run_exp07(args.workers, full_30=args.exp07_full30)
    if run_all or "exp06a" in exps:
        run_exp06a(args.workers)
    if run_all or "exp05b" in exps:
        run_exp05b(args.workers)


if __name__ == "__main__":
    main()
