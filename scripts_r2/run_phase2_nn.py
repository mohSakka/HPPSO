"""Phase 2 Neural Network benchmarks: Repeated CV + Val Selection (EXP-11), Fair Tuning (EXP-04), Wall-Clock GD (EXP-12)."""

from __future__ import annotations

import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from pathlib import Path
import platform
import random
import statistics
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import KFold, StratifiedKFold

from hppso.algorithms import CSA, GWO, HCLPSO, HPPSO, PSO, SHADE, CSAOrig, SepCMAES, run_ga_mpc
from hppso.experiments.train_neural_network import DATASETS, layer_widths
from hppso.nn.simple_mlp import SimpleNeuralNetwork
from hppso.nn.training import BudgetReached
from hppso.nn.training_r2 import (
    LINNERUD_TARGETS,
    ValidationTrackingOracle,
    _fit_and_transform_split,
    _load_raw_dataset,
    adam_r2,
    load_linnerud_cv_splits,
    load_partitions_split,
    magd_r2,
    predictive_metrics_r2,
)
from hppso.utils.seeding import algorithm_rng, shared_initial_population

ROOT = Path(__file__).resolve().parents[1]

POP_SIZE = 30
BUDGET = 3_000
BOUNDS = (-2.0, 2.0)
OUTER_SPLIT_SEEDS = (100, 101, 102, 103, 104)
OPT_SEEDS = (0, 1, 2, 3, 4)

HPPSO_NN_PRIOR = dict(
    socialism_threshold=0.4,
    alpha_curio=0.08,
    eta=0.03,
    lam=0.6,
    stagnation_threshold=5,
)
HPPSO_DEFAULT = dict(
    socialism_threshold=0.5,
    alpha_curio=0.05,
    eta=0.001,
    lam=0.4,
    stagnation_threshold=10,
)

EXP11_ALGORITHMS = (
    "HPPSO",
    "HPPSO-Default",
    "PSO",
    "PSO-Acc2",
    "PSO-m",
    "PSO-RIW",
    "HCLPSO",
    "GWO",
    "CSA-Orig",
    "CSA-Mod",
    "Sep-CMA-ES",
    "SHADE",
    "GA-MPC",
    "Adam",
    "MAGD",
)

TUNE_DATASETS = ("california_housing", "diabetes", "digits", "breast_cancer")


def _peak_rss_mib() -> float:
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        proc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        pass
    return float("nan")


def _hardware_metadata() -> dict:
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        ms = MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(ms)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        ram_gb = round(ms.ullTotalPhys / (1024.0**3), 2)
    except Exception:
        ram_gb = None

    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "total_ram_gb": ram_gb,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "env_threads": {
            k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        },
    }


def _build_nn_tuning_grids() -> dict[str, list[tuple[str, dict]]]:
    """12 deterministic configs each for HPPSO, PSO, SHADE, HCLPSO, Adam."""
    hppso_list = [
        ("cfg_00_default", HPPSO_DEFAULT),
        ("cfg_01_prior_nn", HPPSO_NN_PRIOR),
        ("cfg_02_prior_cec", dict(socialism_threshold=0.2, alpha_curio=0.03, eta=0.1, lam=0.4, stagnation_threshold=5)),
        ("cfg_03", dict(socialism_threshold=0.5, alpha_curio=0.05, eta=0.01, lam=0.4, stagnation_threshold=10)),
        ("cfg_04", dict(socialism_threshold=0.5, alpha_curio=0.05, eta=0.03, lam=0.4, stagnation_threshold=10)),
        ("cfg_05", dict(socialism_threshold=0.3, alpha_curio=0.02, eta=0.01, lam=0.2, stagnation_threshold=5)),
        ("cfg_06", dict(socialism_threshold=0.7, alpha_curio=0.10, eta=0.03, lam=0.6, stagnation_threshold=20)),
        ("cfg_07", dict(socialism_threshold=0.8, alpha_curio=0.03, eta=0.003, lam=0.2, stagnation_threshold=10)),
        ("cfg_08", dict(socialism_threshold=0.3, alpha_curio=0.08, eta=0.02, lam=0.5, stagnation_threshold=5)),
        ("cfg_09", dict(socialism_threshold=0.4, alpha_curio=0.05, eta=0.05, lam=0.7, stagnation_threshold=5)),
        ("cfg_10", dict(socialism_threshold=0.6, alpha_curio=0.08, eta=0.01, lam=0.4, stagnation_threshold=15)),
        ("cfg_11", dict(socialism_threshold=0.2, alpha_curio=0.06, eta=0.05, lam=0.6, stagnation_threshold=10)),
    ]

    pso_list = []
    idx = 0
    for w in (0.4, 0.65, 0.729):
        for c1, c2 in ((1.0, 1.0), (1.49445, 1.49445), (1.7, 1.7), (2.0, 2.0)):
            pso_list.append((f"cfg_{idx:02d}", dict(w=w, c1=c1, c2=c2, mutation_rate=0.0)))
            idx += 1

    shade_list = []
    idx = 0
    for H in (20, 50, 100):
        for p_best_frac in (0.05, 0.10, 0.15, 0.20):
            shade_list.append((f"cfg_{idx:02d}", dict(H=H, p_best_frac=p_best_frac)))
            idx += 1

    hclpso_list = []
    idx = 0
    for explore_ratio in (0.25, 0.375, 0.50):
        for refresh_gap in (3, 5, 7, 10):
            hclpso_list.append((f"cfg_{idx:02d}", dict(explore_ratio=explore_ratio, refresh_gap=refresh_gap)))
            idx += 1

    adam_list = []
    idx = 0
    for lr in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2):
        for beta1 in (0.9, 0.95):
            adam_list.append((f"cfg_{idx:02d}", dict(lr=lr, beta1=beta1)))
            idx += 1

    return {
        "HPPSO": hppso_list,
        "PSO": pso_list,
        "SHADE": shade_list,
        "HCLPSO": hclpso_list,
        "Adam": adam_list,
    }


def _run_nn_single(
    *,
    dataset: str,
    partitions: dict,
    target_scaler,
    split_id: int,
    algo_name: str,
    base_algo: str,
    seed: int,
    budget: int | None = BUDGET,
    wall_clock_limit: float | None = None,
    algo_kwargs: dict | None = None,
    seed_label: str | None = None,
    snapshot_fractions: tuple[float, ...] = (),
) -> tuple[dict, list[dict]]:
    """Run one NN training + validation checkpoint + isolated test evaluation."""
    X_tr, y_tr = partitions["train"]
    X_va, y_va = partitions["validation"]
    X_te, y_te = partitions["test"]
    classification = target_scaler is None

    widths = layer_widths(X_tr.shape[1], y_tr.shape[1])
    nn = SimpleNeuralNetwork(*widths)
    dim = len(nn.get_weights_flat())
    lower = np.full(dim, BOUNDS[0], dtype=np.float64)
    upper = np.full(dim, BOUNDS[1], dtype=np.float64)
    bounds_list = [(BOUNDS[0], BOUNDS[1])] * dim

    suite_tag = f"nn_r2_{dataset}"
    prob_tag = f"split_{split_id}"
    x0, x0_sha = shared_initial_population(suite_tag, prob_tag, seed, POP_SIZE, lower, upper)
    rng = algorithm_rng(suite_tag, prob_tag, seed, seed_label or algo_name)
    legacy_seed = int(rng.integers(0, 2**31 - 1))

    oracle = ValidationTrackingOracle(
        nn,
        X_tr,
        y_tr,
        X_va,
        y_va,
        classification,
        budget=budget,
        wall_clock_limit=wall_clock_limit,
        val_check_interval=POP_SIZE if base_algo not in ("Adam",) else 15,
        snapshot_fractions=snapshot_fractions,
    )

    kwargs = dict(algo_kwargs or {})
    np_state = np.random.get_state()
    py_state = random.getstate()
    guard_iters = 10_000_000
    schedule_iters = max(1, (budget - POP_SIZE) // POP_SIZE) if budget else 100

    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    try:
        np.random.seed(legacy_seed)
        random.seed(legacy_seed)

        if base_algo in ("HPPSO", "HPPSO-Default"):
            if base_algo == "HPPSO" and not kwargs:
                kwargs = dict(HPPSO_NN_PRIOR)
            elif base_algo == "HPPSO-Default":
                opts = dict(HPPSO_DEFAULT)
                opts.update(kwargs)
                kwargs = opts
            HPPSO(
                oracle,
                n_pop=POP_SIZE,
                dimensions=dim,
                max_it=guard_iters,
                bounds=(lower, upper),
                initial_positions=x0,
                **kwargs,
            ).optimize()
        elif base_algo == "PSO":
            opts = dict(mutation_rate=0.0)
            opts.update(kwargs)
            PSO(oracle, bounds_list, POP_SIZE, guard_iters, initial_positions=x0, **opts).optimize()
        elif base_algo == "PSO-Acc2":
            PSO(oracle, bounds_list, POP_SIZE, guard_iters, c1=1.0, c2=1.0, mutation_rate=0.0, initial_positions=x0).optimize()
        elif base_algo == "PSO-m":
            PSO(
                oracle,
                bounds_list,
                POP_SIZE,
                guard_iters,
                mutation_rate=0.05,
                gaussian_mutation_strength=0.1,
                initial_positions=x0,
            ).optimize()
        elif base_algo == "PSO-RIW":
            PSO(
                oracle,
                bounds_list,
                POP_SIZE,
                guard_iters,
                w_random_range=(0.4, 0.9),
                mutation_rate=0.0,
                initial_positions=x0,
            ).optimize()
        elif base_algo == "HCLPSO":
            HCLPSO(oracle, bounds_list, POP_SIZE, guard_iters, initial_positions=x0, rng=rng, **kwargs).optimize()
        elif base_algo == "GWO":
            GWO(oracle, bounds_list, POP_SIZE, guard_iters, initial_positions=x0).optimize()
        elif base_algo == "CSA-Orig":
            CSAOrig(
                oracle,
                bounds_list,
                POP_SIZE,
                guard_iters,
                schedule_iterations=schedule_iters,
                initial_positions=x0,
                rng=rng,
            ).optimize()
        elif base_algo in ("CSA-Mod", "CSA"):
            CSA(oracle, bounds_list, POP_SIZE, guard_iters, initial_positions=x0).optimize()
        elif base_algo == "Sep-CMA-ES":
            opt = SepCMAES(
                oracle,
                N=dim,
                lower_bounds=lower,
                upper_bounds=upper,
                initial_sigma=1.0,
                max_iterations=guard_iters,
                pop_size=POP_SIZE,
                max_total_evaluations=(budget + 1) if budget else guard_iters,
                initial_mean=x0.mean(axis=0),
            )
            opt.stopfitness = -np.inf
            opt.optimize()
        elif base_algo == "SHADE":
            opts = dict(H=50)
            opts.update(kwargs)
            SHADE(oracle, bounds_list, POP_SIZE, guard_iters, initial_positions=x0, **opts).optimize()
        elif base_algo == "GA-MPC":
            run_ga_mpc(oracle, dim, lower, upper, ps=POP_SIZE, max_gen=None, initial_positions=x0)
        elif base_algo == "Adam":
            adam_r2(oracle, lower, upper, legacy_seed, initial_weights=x0[0], **kwargs)
        elif base_algo == "MAGD":
            magd_r2(oracle, lower, upper, POP_SIZE, legacy_seed, initial_positions=x0)
        else:
            raise ValueError(f"Unknown NN algorithm: {base_algo}")
    except BudgetReached:
        pass
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)

    wall_sec = time.perf_counter() - wall_start
    cpu_sec = time.process_time() - cpu_start
    oracle.finalize()

    if oracle.best_val_weights is None:
        raise RuntimeError(f"{algo_name} on {dataset} split={split_id} seed={seed} produced no validation checkpoint")

    target_names = LINNERUD_TARGETS if dataset == "linnerud" else None

    # Evaluate selected validation-best model ONCE on validation and ONCE on untouched test
    nn.set_weights_flat(oracle.best_val_weights)
    val_metrics = predictive_metrics_r2(nn, X_va, y_va, target_scaler, target_names=target_names)
    test_metrics = predictive_metrics_r2(nn, X_te, y_te, target_scaler, target_names=target_names)

    row = {
        "dataset": dataset,
        "task": DATASETS[dataset][1],
        "split_id": int(split_id),
        "seed": int(seed),
        "algorithm": algo_name,
        "dimension": int(dim),
        "x0_sha256": x0_sha,
        "evaluations": int(oracle.evaluations),
        "gradient_evaluations": int(oracle.gradient_evaluations),
        "best_train_loss": float(oracle.best_train_score),
        "best_val_loss": float(oracle.best_val_loss),
        "best_val_evals": int(oracle.best_val_evals),
        "wall_seconds": float(wall_sec),
        "cpu_seconds": float(cpu_sec),
        "peak_rss_mib": _peak_rss_mib(),
    }
    for k, v in val_metrics.items():
        row[f"val_{k}"] = float(v)
    for k, v in test_metrics.items():
        row[f"test_{k}"] = float(v)

    curve_rows = []
    for snap in oracle.snapshots:
        nn.set_weights_flat(snap["weights"])
        s_test = predictive_metrics_r2(nn, X_te, y_te, target_scaler, target_names=target_names)
        c_row = {
            "dataset": dataset,
            "task": DATASETS[dataset][1],
            "split_id": int(split_id),
            "seed": int(seed),
            "algorithm": algo_name,
            "fraction": float(snap["fraction"]),
            "wall_seconds": float(snap["wall_seconds"]),
            "evaluations": int(snap["evaluations"]),
            "gradient_evaluations": int(snap["gradient_evaluations"]),
            "train_loss": float(snap["train_loss"]),
            "best_val_loss": float(snap["best_val_loss"]),
        }
        for k, v in s_test.items():
            c_row[f"test_{k}"] = float(v)
        curve_rows.append(c_row)

    return row, curve_rows


@lru_cache(maxsize=64)
def _cached_split(dataset: str, split_id: int):
    if dataset == "linnerud":
        folds = load_linnerud_cv_splits(n_splits=5, n_repeats=5, random_state=42)
        f = folds[split_id]
        return f["partitions"], f["target_scaler"], f["split_rows"]
    split_seed = OUTER_SPLIT_SEEDS[split_id]
    return load_partitions_split(dataset, split_seed=split_seed, sample_cap=2000)


def _exp11_worker(task: dict) -> str:
    for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_key] = "1"

    ckpt = Path(task["checkpoint"])
    if ckpt.exists():
        return f"SKIP {ckpt.name}"

    dataset = task["dataset"]
    algo = task["arm_label"]
    base_algo = task["base_algo"]
    kwargs = task.get("algo_kwargs")
    seed_label = task.get("seed_label")

    rows = []
    if dataset == "linnerud":
        for split_id in range(25):
            parts, scaler, split_rows = _cached_split(dataset, split_id)
            row, _ = _run_nn_single(
                dataset=dataset,
                partitions=parts,
                target_scaler=scaler,
                split_id=split_id,
                algo_name=algo,
                base_algo=base_algo,
                seed=split_id,  # 25 CV folds with unique seed per fold
                budget=BUDGET,
                algo_kwargs=kwargs,
                seed_label=seed_label,
            )
            row["split_hash"] = str(hash(tuple(split_rows["test"])))
            rows.append(row)
    else:
        for split_id in range(len(OUTER_SPLIT_SEEDS)):
            parts, scaler, _ = _cached_split(dataset, split_id)
            for seed in OPT_SEEDS:
                row, _ = _run_nn_single(
                    dataset=dataset,
                    partitions=parts,
                    target_scaler=scaler,
                    split_id=split_id,
                    algo_name=algo,
                    base_algo=base_algo,
                    seed=seed,
                    budget=BUDGET,
                    algo_kwargs=kwargs,
                    seed_label=seed_label,
                )
                rows.append(row)

    df = pd.DataFrame(rows)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt.with_name(ckpt.name + f".{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, ckpt)
    return f"DONE {ckpt.name} ({len(df)} runs, t={df['wall_seconds'].sum():.1f}s)"


def _exp04_nn_tune_worker(task: dict) -> str:
    for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_key] = "1"
    ckpt = Path(task["checkpoint"])
    if ckpt.exists():
        return f"SKIP {ckpt.name}"

    dataset = task["dataset"]
    X_all, y_all, labels, classification, src = _load_raw_dataset(dataset, sample_cap=2000)
    # Use ONLY train+val pool of split_seed=100 (disjoint from test) -> inner 3-fold CV
    from sklearn.model_selection import train_test_split

    train_val_idx, _ = train_test_split(np.arange(len(X_all)), test_size=0.2, random_state=100, stratify=labels)
    if classification:
        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=777)
        split_iter = splitter.split(train_val_idx, labels[train_val_idx])
    else:
        splitter = KFold(n_splits=3, shuffle=True, random_state=777)
        split_iter = splitter.split(train_val_idx)

    rows = []
    for fold_idx, (tr_rel, va_rel) in enumerate(split_iter):
        tr_idx = train_val_idx[tr_rel]
        va_idx = train_val_idx[va_rel]
        # Pass empty test dummy strictly isolated from inner CV (never evaluated in tuning!)
        parts, scaler, _ = _fit_and_transform_split(
            X_all, y_all, tr_idx, va_idx, va_idx[:0], src, classification
        )
        # Re-use run helper on inner fold using X_va as validation (and dummy test = X_va? NO: evaluate val_metrics only!)
        X_tr, y_tr = parts["train"]
        X_va, y_va = parts["validation"]
        for seed in (0, 1):
            parts_inner = {"train": (X_tr, y_tr), "validation": (X_va, y_va), "test": (X_va, y_va)}
            row, _ = _run_nn_single(
                dataset=dataset,
                partitions=parts_inner,
                target_scaler=scaler,
                split_id=900 + fold_idx,
                algo_name=task["arm_label"],
                base_algo=task["base_algo"],
                seed=seed,
                budget=BUDGET,
                algo_kwargs=task["algo_kwargs"],
                seed_label=f"tune_{task['arm_label']}",
            )
            row["config_name"] = task["config_name"]
            row["inner_fold"] = fold_idx
            rows.append(row)

    df = pd.DataFrame(rows)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt.with_name(ckpt.name + f".{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, ckpt)
    return f"DONE {ckpt.name}"


def run_smoke() -> None:
    smoke_ds = ("diabetes", "digits", "semeion")
    smoke_algos = ("HPPSO", "HCLPSO", "Adam", "MAGD")
    print("=== NN Phase 2 Smoke Test (1 split x 1 seed) ===")
    for ds in smoke_ds:
        parts, scaler, _ = _cached_split(ds, 0)
        for algo in smoke_algos:
            row, _ = _run_nn_single(
                dataset=ds,
                partitions=parts,
                target_scaler=scaler,
                split_id=0,
                algo_name=algo,
                base_algo=algo,
                seed=0,
                budget=BUDGET,
            )
            metric_k = "test_macro_f1" if scaler is None else "test_rmse"
            print(
                f"  {ds:10s} | {algo:8s} | dim={row['dimension']:5d} | "
                f"wall={row['wall_seconds']:.3f}s | {metric_k}={row[metric_k]:.4f}",
                flush=True,
            )


def run_exp11(workers: int) -> None:
    out_dir = ROOT / "results_r2" / "phase2" / "exp11_nn_cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Save outer split manifest for auditability
    split_manifest = {}
    for ds in DATASETS:
        if ds == "linnerud":
            split_manifest[ds] = [load_linnerud_cv_splits(5, 5, 42)[i]["split_rows"] for i in range(25)]
        else:
            split_manifest[ds] = {f"split_{i}": _cached_split(ds, i)[2] for i in range(len(OUTER_SPLIT_SEEDS))}
    (out_dir / "exp11_split_manifest.json").write_text(json.dumps(split_manifest), encoding="utf-8")

    tasks = []
    for ds in DATASETS:
        for algo in EXP11_ALGORITHMS:
            tasks.append(
                dict(
                    dataset=ds,
                    arm_label=algo,
                    base_algo=algo,
                    checkpoint=str(out_dir / "checkpoints" / f"{ds}__{algo}.csv"),
                )
            )
    pending = [t for t in tasks if not Path(t["checkpoint"]).exists()]
    print(f"EXP-11 NN Repeated CV: {len(tasks)} blocks, {len(pending)} pending (workers={workers})", flush=True)
    t0 = time.perf_counter()
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_exp11_worker, t) for t in pending]
            done = 0
            for fut in as_completed(futs):
                done += 1
                msg = fut.result()
                if done % 15 == 0 or done == len(pending):
                    print(f"  [EXP-11 {done}/{len(pending)}] {msg}", flush=True)
    df = pd.concat([pd.read_csv(t["checkpoint"]) for t in tasks], ignore_index=True)
    df.sort_values(["dataset", "algorithm", "split_id", "seed"], inplace=True)
    df.to_csv(out_dir / "exp11_nn_cv_runs.csv", index=False)
    print(f"EXP-11 complete in {time.perf_counter() - t0:.1f}s -> {len(df)} rows")


def run_exp04_nn(workers: int) -> None:
    out_dir = ROOT / "results_r2" / "phase2" / "exp04_nn_tuning"
    out_dir.mkdir(parents=True, exist_ok=True)
    grids = _build_nn_tuning_grids()

    tune_tasks = []
    for algo, cfg_list in grids.items():
        for ds in TUNE_DATASETS:
            for cfg_name, cfg_params in cfg_list:
                tune_tasks.append(
                    dict(
                        dataset=ds,
                        arm_label=f"{algo}__{cfg_name}",
                        base_algo=algo,
                        config_name=cfg_name,
                        algo_kwargs=cfg_params,
                        checkpoint=str(out_dir / "checkpoints_tune" / f"{ds}__{algo}__{cfg_name}.csv"),
                    )
                )

    pending_t = [t for t in tune_tasks if not Path(t["checkpoint"]).exists()]
    print(f"EXP-04 NN inner-CV tuning: {len(tune_tasks)} blocks, {len(pending_t)} pending", flush=True)
    if pending_t:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_exp04_nn_tune_worker, t) for t in pending_t]
            done = 0
            for fut in as_completed(futs):
                done += 1
                msg = fut.result()
                if done % 20 == 0 or done == len(pending_t):
                    print(f"  [NN-Tune {done}/{len(pending_t)}] {msg}", flush=True)

    tune_df = pd.concat([pd.read_csv(t["checkpoint"]) for t in tune_tasks], ignore_index=True)
    tune_df["base_algo"] = tune_df["algorithm"].str.split("__").str[0]
    tune_df.to_csv(out_dir / "exp04_nn_tune_runs.csv", index=False)

    winners = {}
    sel_rows = []
    for algo, cfg_list in grids.items():
        sub = tune_df[tune_df["base_algo"] == algo]
        ranks = {name: [] for name, _ in cfg_list}
        for ds in TUNE_DATASETS:
            is_clf = DATASETS[ds][1] == "Classification"
            col = "val_macro_f1" if is_clf else "val_rmse"
            med = sub[sub["dataset"] == ds].groupby("config_name")[col].median()
            vals = [float(med[name]) for name, _ in cfg_list]
            rk = rankdata([-v for v in vals] if is_clf else vals, method="average")
            for (name, _), r in zip(cfg_list, rk):
                ranks[name].append(float(r))
        mean_ranks = {name: float(np.mean(v)) for name, v in ranks.items()}
        best_name = min(mean_ranks, key=mean_ranks.get)
        best_params = dict(cfg_list)[best_name]
        winners[algo] = dict(config_name=best_name, mean_rank=mean_ranks[best_name], params=best_params)
        for name, _ in cfg_list:
            sel_rows.append(
                dict(
                    algorithm=algo,
                    config_name=name,
                    mean_rank=mean_ranks[name],
                    selected=(name == best_name),
                    params_json=json.dumps(dict(cfg_list)[name], sort_keys=True),
                )
            )
    (out_dir / "exp04_nn_selected.json").write_text(json.dumps(winners, indent=2), encoding="utf-8")
    pd.DataFrame(sel_rows).to_csv(out_dir / "exp04_nn_tuning_ranks.csv", index=False)
    print("EXP-04 NN winners:", json.dumps(winners, indent=2), flush=True)

    eval_tasks = []
    for ds in DATASETS:
        for algo, info in winners.items():
            arm = f"{algo}-FairTuned"
            eval_tasks.append(
                dict(
                    dataset=ds,
                    arm_label=arm,
                    base_algo=algo,
                    algo_kwargs=info["params"],
                    seed_label=arm,
                    checkpoint=str(out_dir / "checkpoints_eval" / f"{ds}__{arm}.csv"),
                )
            )
    pending_e = [t for t in eval_tasks if not Path(t["checkpoint"]).exists()]
    print(f"EXP-04 NN outer eval: {len(eval_tasks)} blocks, {len(pending_e)} pending", flush=True)
    if pending_e:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_exp11_worker, t) for t in pending_e]
            done = 0
            for fut in as_completed(futs):
                done += 1
                msg = fut.result()
                if done % 10 == 0 or done == len(pending_e):
                    print(f"  [NN-Eval {done}/{len(pending_e)}] {msg}", flush=True)

    eval_df = pd.concat([pd.read_csv(t["checkpoint"]) for t in eval_tasks], ignore_index=True)
    eval_df.sort_values(["dataset", "algorithm", "split_id", "seed"], inplace=True)
    eval_df.to_csv(out_dir / "exp04_nn_eval_runs.csv", index=False)
    print(f"EXP-04 NN complete -> {len(eval_df)} rows")


def run_exp12_sequential() -> None:
    """Sequential single-threaded wall-clock-matched NN comparison (OMP_NUM_THREADS=1)."""
    out_dir = ROOT / "results_r2" / "phase2" / "exp12_nn_wallclock"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hardware_metadata.json").write_text(json.dumps(_hardware_metadata(), indent=2), encoding="utf-8")

    sel_path = ROOT / "results_r2" / "phase2" / "exp04_nn_tuning" / "exp04_nn_selected.json"
    adam_tuned_params = {"lr": 0.003, "beta1": 0.9}
    if sel_path.exists():
        adam_tuned_params = json.loads(sel_path.read_text(encoding="utf-8"))["Adam"]["params"]

    all_run_dfs = []
    all_curve_dfs = []
    t0_all = time.perf_counter()

    for idx_ds, ds in enumerate(DATASETS, start=1):
        hp_ckpt = ckpt_dir / f"{ds}__HPPSO.csv"
        if not hp_ckpt.exists():
            hp_rows = []
            if ds == "linnerud":
                for split_id in range(25):
                    parts, scaler, _ = _cached_split(ds, split_id)
                    r, _ = _run_nn_single(
                        dataset=ds,
                        partitions=parts,
                        target_scaler=scaler,
                        split_id=split_id,
                        algo_name="HPPSO",
                        base_algo="HPPSO",
                        seed=split_id,
                        budget=BUDGET,
                    )
                    hp_rows.append(r)
            else:
                for split_id in range(len(OUTER_SPLIT_SEEDS)):
                    parts, scaler, _ = _cached_split(ds, split_id)
                    for seed in OPT_SEEDS:
                        r, _ = _run_nn_single(
                            dataset=ds,
                            partitions=parts,
                            target_scaler=scaler,
                            split_id=split_id,
                            algo_name="HPPSO",
                            base_algo="HPPSO",
                            seed=seed,
                            budget=BUDGET,
                        )
                        hp_rows.append(r)
            pd.DataFrame(hp_rows).to_csv(hp_ckpt, index=False)

        hp_df = pd.read_csv(hp_ckpt)
        all_run_dfs.append(hp_df)
        target_wall = float(hp_df["wall_seconds"].median())
        print(f"[{idx_ds:02d}/20] EXP-12 {ds:18s}: HPPSO median wall={target_wall:.3f}s", flush=True)

        matched_arms = [
            ("PSO-WallMatched", "PSO", None),
            ("Adam-Default-WallMatched", "Adam", {"lr": 1e-3, "beta1": 0.9}),
            ("Adam-Tuned-WallMatched", "Adam", adam_tuned_params),
            ("MAGD-WallMatched", "MAGD", None),
        ]
        for arm_label, base_algo, kwargs in matched_arms:
            r_ckpt = ckpt_dir / f"{ds}__{arm_label}.csv"
            c_ckpt = ckpt_dir / f"{ds}__{arm_label}__curves.csv"
            if not (r_ckpt.exists() and c_ckpt.exists()):
                r_rows, c_rows = [], []
                if ds == "linnerud":
                    for split_id in range(25):
                        parts, scaler, _ = _cached_split(ds, split_id)
                        r, cs = _run_nn_single(
                            dataset=ds,
                            partitions=parts,
                            target_scaler=scaler,
                            split_id=split_id,
                            algo_name=arm_label,
                            base_algo=base_algo,
                            seed=split_id,
                            budget=None,
                            wall_clock_limit=target_wall,
                            algo_kwargs=kwargs,
                            seed_label=arm_label,
                            snapshot_fractions=(0.25, 0.50, 0.75, 1.0),
                        )
                        r["target_hppso_wall_seconds"] = target_wall
                        r_rows.append(r)
                        c_rows.extend(cs)
                else:
                    for split_id in range(len(OUTER_SPLIT_SEEDS)):
                        parts, scaler, _ = _cached_split(ds, split_id)
                        for seed in OPT_SEEDS:
                            r, cs = _run_nn_single(
                                dataset=ds,
                                partitions=parts,
                                target_scaler=scaler,
                                split_id=split_id,
                                algo_name=arm_label,
                                base_algo=base_algo,
                                seed=seed,
                                budget=None,
                                wall_clock_limit=target_wall,
                                algo_kwargs=kwargs,
                                seed_label=arm_label,
                                snapshot_fractions=(0.25, 0.50, 0.75, 1.0),
                            )
                            r["target_hppso_wall_seconds"] = target_wall
                            r_rows.append(r)
                            c_rows.extend(cs)
                pd.DataFrame(r_rows).to_csv(r_ckpt, index=False)
                pd.DataFrame(c_rows).to_csv(c_ckpt, index=False)

            all_run_dfs.append(pd.read_csv(r_ckpt))
            all_curve_dfs.append(pd.read_csv(c_ckpt))

    runs_df = pd.concat(all_run_dfs, ignore_index=True)
    curves_df = pd.concat(all_curve_dfs, ignore_index=True)
    runs_df.to_csv(out_dir / "exp12_wallclock_runs.csv", index=False)
    curves_df.to_csv(out_dir / "exp12_wallclock_curves.csv", index=False)
    print(f"EXP-12 sequential wall-clock complete in {time.perf_counter() - t0_all:.1f}s -> {len(runs_df)} runs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--exp", choices=("exp11", "exp04", "exp12", "all"), default="all")
    args = parser.parse_args()

    if args.smoke:
        run_smoke()
        return
    if args.exp in ("exp11", "all"):
        run_exp11(args.workers)
    if args.exp in ("exp04", "all"):
        run_exp04_nn(args.workers)
    if args.exp in ("exp12", "all"):
        run_exp12_sequential()


if __name__ == "__main__":
    main()
