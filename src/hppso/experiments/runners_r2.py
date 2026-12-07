"""Unified paired-initialization benchmark runners for Major Revision (Phase 2)."""

from __future__ import annotations

import random
import time
from typing import Any

import numpy as np

from hppso.algorithms import (
    APSO,
    CLPSO,
    CMAES,
    CSA,
    GWO,
    HCLPSO,
    HPPSO,
    PSO,
    RCI_PSO,
    SHADE,
    CSAOrig,
    SepCMAES,
    run_ga_mpc,
)
from hppso.utils.seeding import algorithm_rng, shared_initial_population

ALL_COMPARATORS_MATH = (
    "HPPSO",
    "PSO",
    "PSO-Acc2",
    "PSO-m",
    "PSO-RIW",
    "CLPSO",
    "APSO",
    "HCLPSO",
    "RCI-PSO",
    "CSA-Orig",
    "CSA-Mod",
    "GA-MPC",
    "GWO",
    "SHADE",
)

ALL_COMPARATORS_CEC2011 = (
    "HPPSO",
    "HPPSO-Default",
    "PSO",
    "PSO-Acc2",
    "PSO-m",
    "PSO-RIW",
    "CLPSO",
    "APSO",
    "HCLPSO",
    "RCI-PSO",
    "CSA-Orig",
    "CSA-Mod",
    "GA-MPC",
    "GWO",
    "SHADE",
    "CMA-ES",
)


class BudgetReachedR2(BaseException):
    """Exact FE-budget interrupt signal."""


class PairedObjective:
    """Budget-enforcing objective wrapper that logs initial population and best score."""

    def __init__(self, func, budget: int, pop_size: int, *, allow_nonfinite: bool = False, batch_func=None):
        self.func = func
        self.batch_func = batch_func
        self.budget = int(budget)
        self.pop_size = int(pop_size)
        self.allow_nonfinite = bool(allow_nonfinite)
        self.count = 0
        self.nonfinite_candidates = 0
        self.initial_best = float("inf")
        self.best = float("inf")

    def evaluation_progress(self) -> float:
        return self.count / float(self.budget)

    def eval_batch(self, X: np.ndarray) -> np.ndarray:
        """Evaluate up to remaining budget rows in one batch, updating counters identically to scalar calls."""
        rem = self.budget - self.count
        if rem <= 0:
            raise BudgetReachedR2
        arr = np.asarray(X, dtype=np.float64)
        k = len(arr)
        take = min(k, rem)
        sub = arr[:take]

        if self.batch_func is not None:
            raw = np.asarray(self.batch_func(sub), dtype=np.float64).ravel()
        else:
            raw = np.array([float(self.func(row)) for row in sub], dtype=np.float64)

        bad_mask = ~np.isfinite(raw)
        if np.any(bad_mask):
            if not self.allow_nonfinite:
                first_bad = int(np.flatnonzero(bad_mask)[0])
                raise FloatingPointError(f"Non-finite objective value {raw[first_bad]} at eval {self.count + first_bad + 1}")
            self.nonfinite_candidates += int(np.sum(bad_mask))
            raw = np.where(bad_mask, np.inf, raw)

        prev_count = self.count
        self.count += take
        fin = raw[np.isfinite(raw)]
        if fin.size > 0:
            b = float(np.min(fin))
            if b < self.best:
                self.best = b
            if prev_count < self.pop_size:
                init_take = min(take, self.pop_size - prev_count)
                init_fin = raw[:init_take]
                init_fin = init_fin[np.isfinite(init_fin)]
                if init_fin.size > 0:
                    ib = float(np.min(init_fin))
                    if ib < self.initial_best:
                        self.initial_best = ib

        if self.count == self.budget or take < k:
            raise BudgetReachedR2
        return raw

    def __call__(self, x) -> float:
        if self.count >= self.budget:
            raise BudgetReachedR2
        self.count += 1
        val = float(self.func(x))
        if not np.isfinite(val):
            if not self.allow_nonfinite:
                raise FloatingPointError(f"Non-finite objective value {val} at eval {self.count}")
            self.nonfinite_candidates += 1
            val = float("inf")
        if np.isfinite(val):
            if val < self.best:
                self.best = val
            if self.count <= self.pop_size and val < self.initial_best:
                self.initial_best = val
        if self.count == self.budget:
            raise BudgetReachedR2
        return val


def _bounds_list(dim: int, lb: np.ndarray, ub: np.ndarray) -> list[tuple[float, float]]:
    return [(float(lb[i]), float(ub[i])) for i in range(dim)]


def run_paired_trial(
    suite_tag: str,
    problem_name: str,
    obj_func,
    dim: int,
    lb,
    ub,
    pop_size: int,
    budget: int,
    seed: int,
    algo_name: str,
    *,
    algo_kwargs: dict[str, Any] | None = None,
    x0_override: tuple[np.ndarray, str] | None = None,
    algo_seed_label: str | None = None,
    allow_nonfinite: bool = False,
    batch_func=None,
) -> dict[str, Any]:
    """Execute one algorithm trial with strictly shared X^(0) and orthogonal RNG stream."""
    lb_arr = np.full(dim, float(lb), dtype=np.float64) if np.isscalar(lb) else np.asarray(lb, dtype=np.float64)
    ub_arr = np.full(dim, float(ub), dtype=np.float64) if np.isscalar(ub) else np.asarray(ub, dtype=np.float64)
    bounds_list = _bounds_list(dim, lb_arr, ub_arr)

    if x0_override is not None:
        x0, x0_sha = x0_override
    else:
        x0, x0_sha = shared_initial_population(suite_tag, problem_name, seed, pop_size, lb_arr, ub_arr)

    rng_label = algo_seed_label or algo_name
    rng = algorithm_rng(suite_tag, problem_name, seed, rng_label)
    legacy_seed = int(rng.integers(0, 2**31 - 1))

    obj = PairedObjective(
        obj_func, budget=budget, pop_size=pop_size, allow_nonfinite=allow_nonfinite, batch_func=batch_func
    )
    kwargs = dict(algo_kwargs or {})

    np_state = np.random.get_state()
    py_state = random.getstate()
    started = time.perf_counter()
    guard_iters = budget + 1
    schedule_iters = max(1, (budget - pop_size) // pop_size)

    try:
        np.random.seed(legacy_seed)
        random.seed(legacy_seed)

        if algo_name in ("HPPSO", "HPPSO-Default"):
            if algo_name == "HPPSO-Default":
                defaults = dict(socialism_threshold=0.5, alpha_curio=0.05, eta=0.001, lam=0.4, stagnation_threshold=10)
                defaults.update(kwargs)
                kwargs = defaults
            HPPSO(
                obj,
                n_pop=pop_size,
                dimensions=dim,
                max_it=guard_iters,
                bounds=(lb_arr, ub_arr),
                initial_positions=x0,
                **kwargs,
            ).optimize()
        elif algo_name == "PSO":
            opts = dict(mutation_rate=0.0)
            opts.update(kwargs)
            PSO(obj, bounds_list, pop_size, guard_iters, initial_positions=x0, **opts).optimize()
        elif algo_name == "PSO-Acc2":
            opts = dict(c1=1.0, c2=1.0, mutation_rate=0.0)
            opts.update(kwargs)
            PSO(obj, bounds_list, pop_size, guard_iters, initial_positions=x0, **opts).optimize()
        elif algo_name == "PSO-m":
            PSO(
                obj,
                bounds_list,
                pop_size,
                guard_iters,
                mutation_rate=0.05,
                gaussian_mutation_strength=0.1,
                initial_positions=x0,
                **kwargs,
            ).optimize()
        elif algo_name == "PSO-RIW":
            PSO(
                obj,
                bounds_list,
                pop_size,
                guard_iters,
                w_random_range=(0.4, 0.9),
                mutation_rate=0.0,
                initial_positions=x0,
                **kwargs,
            ).optimize()
        elif algo_name == "CLPSO":
            CLPSO(obj, bounds_list, pop_size, guard_iters, initial_positions=x0, rng=rng, **kwargs).optimize()
        elif algo_name == "APSO":
            APSO(obj, bounds_list, pop_size, guard_iters, initial_positions=x0, rng=rng, **kwargs).optimize()
        elif algo_name == "HCLPSO":
            HCLPSO(obj, bounds_list, pop_size, guard_iters, initial_positions=x0, rng=rng, **kwargs).optimize()
        elif algo_name == "RCI-PSO":
            RCI_PSO(obj, bounds_list, pop_size, guard_iters, initial_positions=x0, rng=rng, **kwargs).optimize()
        elif algo_name == "CSA-Orig":
            CSAOrig(
                obj,
                bounds_list,
                pop_size,
                guard_iters,
                schedule_iterations=schedule_iters,
                initial_positions=x0,
                rng=rng,
                **kwargs,
            ).optimize()
        elif algo_name in ("CSA-Mod", "CSA"):
            CSA(obj, bounds_list, pop_size, guard_iters, initial_positions=x0, **kwargs).optimize()
        elif algo_name == "GA-MPC":
            run_ga_mpc(
                obj,
                dim,
                lb_arr,
                ub_arr,
                ps=pop_size,
                max_gen=None,
                initial_positions=x0,
                **kwargs,
            )
        elif algo_name == "GWO":
            GWO(obj, bounds_list, pop_size, guard_iters, initial_positions=x0, **kwargs).optimize()
        elif algo_name == "SHADE":
            opts = dict(H=50)
            opts.update(kwargs)
            SHADE(obj, bounds_list, pop_size, guard_iters, initial_positions=x0, **opts).optimize()
        elif algo_name in ("CMA-ES", "Sep-CMA-ES"):
            ranges = ub_arr - lb_arr
            sigma = float(0.25 * np.mean(ranges[ranges > 0])) if np.any(ranges > 0) else 0.3
            cls = CMAES if algo_name == "CMA-ES" else SepCMAES
            opt = cls(
                obj,
                N=dim,
                lower_bounds=lb_arr,
                upper_bounds=ub_arr,
                initial_sigma=sigma,
                max_iterations=guard_iters,
                pop_size=pop_size,
                max_total_evaluations=budget + 1,
                initial_mean=x0.mean(axis=0),
            )
            opt.stopfitness = -np.inf
            opt.optimize()
        else:
            raise ValueError(f"Unknown algorithm: {algo_name}")
    except BudgetReachedR2:
        pass
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)

    elapsed = time.perf_counter() - started
    if obj.count != budget or not np.isfinite(obj.best):
        raise RuntimeError(
            f"{algo_name} on {problem_name} seed={seed} finished with count={obj.count}/{budget}, best={obj.best}"
        )

    return {
        "suite_tag": suite_tag,
        "problem": problem_name,
        "dimension": int(dim),
        "algorithm": algo_name,
        "seed": int(seed),
        "population": int(pop_size),
        "budget": int(budget),
        "evaluations": int(obj.count),
        "nonfinite_candidates": int(obj.nonfinite_candidates),
        "x0_sha256": x0_sha,
        "initial_best": float(obj.initial_best),
        "best_score": float(obj.best),
        "elapsed_seconds": float(elapsed),
        "status": "budget_reached",
    }
