"""Unit tests for Phase 2: T20 fix, 5 new comparators, and paired X0 seeding."""

from __future__ import annotations

import unittest
import numpy as np

from hppso.algorithms.apso import APSO, _fuzzy_memberships
from hppso.algorithms.clpso import CLPSO
from hppso.algorithms.csa_orig import CSAOrig
from hppso.algorithms.hclpso import HCLPSO
from hppso.algorithms.rci_pso import RCI_PSO
from hppso.benchmarks.cec2011_r2 import (
    load_cec2011_problem_r2,
    verify_t18_t19_t20_parity,
)
from hppso.experiments.runners_r2 import ALL_COMPARATORS_CEC2011, run_paired_trial


def _sphere(x: np.ndarray) -> float:
    return float(np.sum(np.asarray(x, dtype=np.float64) ** 2))


class TestCEC2011T20Fix(unittest.TestCase):
    def test_t18_t19_parity_and_t20_distinctness(self):
        stats = verify_t18_t19_t20_parity(num_samples=100, seed=12345)
        self.assertLess(stats["max_rel_err_t18"], 1e-10)
        self.assertLess(stats["max_rel_err_t19"], 1e-10)
        self.assertGreater(stats["max_abs_diff_t18_t20"], 1e3)
        self.assertGreater(stats["max_abs_diff_t19_t20"], 1e3)

    def test_loader_returns_valid_bounds_and_fixed_t20(self):
        f3, d3, lb3, ub3 = load_cec2011_problem_r2(3)
        self.assertEqual(d3, 1)
        self.assertAlmostEqual(float(lb3[0]), 0.6)
        self.assertAlmostEqual(float(ub3[0]), 0.9)

        f18, d18, lb18, ub18 = load_cec2011_problem_r2(18)
        f20, d20, lb20, ub20 = load_cec2011_problem_r2(20)
        self.assertEqual(d18, 96)
        self.assertEqual(d20, 96)
        rng = np.random.default_rng(77)
        x = rng.uniform(lb20, ub20)
        self.assertGreater(abs(f18(x) - f20(x)), 100.0)


class TestNewComparators(unittest.TestCase):
    def test_apso_fuzzy_membership_and_bounds(self):
        for f in np.linspace(0.0, 1.0, 21):
            mus = _fuzzy_memberships(float(f))
            self.assertGreater(max(mus), 0.0)
            w = 1.0 / (1.0 + 1.5 * np.exp(-2.6 * f))
            self.assertGreaterEqual(w, 0.3999)
            self.assertLessEqual(w, 0.9002)

    def test_clpso_and_hclpso_exemplar_constraints(self):
        bounds = [(-10.0, 10.0)] * 8
        rng1 = np.random.default_rng(1)
        cl = CLPSO(_sphere, bounds, num_particles=20, max_iterations=10, rng=rng1)
        for i in range(20):
            # At least 1 dimension learns from another particle
            self.assertTrue(np.any(cl.exemplars[i] != i))

        rng2 = np.random.default_rng(2)
        hcl = HCLPSO(_sphere, bounds, num_particles=24, max_iterations=10, rng=rng2)
        self.assertEqual(hcl.n1, 9)  # floor(0.375 * 24)
        self.assertEqual(hcl.n2, 15)
        for i in range(hcl.n1):
            # Exploration subswarm exemplars stay strictly within [0, n1)
            self.assertTrue(np.all(hcl.exemplars[i] < hcl.n1))
            self.assertTrue(np.any(hcl.exemplars[i] != i))

    def test_rci_pso_and_csa_orig_equations(self):
        bounds = [(-5.0, 5.0)] * 6
        rng = np.random.default_rng(3)
        rci = RCI_PSO(_sphere, bounds, num_particles=20, max_iterations=5, rng=rng)
        self.assertEqual(rci.ts_min, 3)
        self.assertEqual(rci.ts_max, 10)
        _, best_rci, _ = rci.optimize()
        self.assertTrue(np.isfinite(best_rci))

        csa = CSAOrig(_sphere, bounds, num_individuals=20, max_iterations=25, rng=np.random.default_rng(4))
        _, best_csa, hist = csa.optimize()
        self.assertEqual(len(hist), 25)
        self.assertTrue(np.isfinite(best_csa))
        self.assertLessEqual(best_csa, hist[0])

    def test_10d_sphere_smoke_convergence_all_5_new(self):
        dim = 10
        lb, ub = -100.0, 100.0
        for algo in ("CLPSO", "APSO", "HCLPSO", "RCI-PSO", "CSA-Orig"):
            res = run_paired_trial(
                suite_tag="smoke_test",
                problem_name="sphere10",
                obj_func=_sphere,
                dim=dim,
                lb=lb,
                ub=ub,
                pop_size=30,
                budget=15000,
                seed=0,
                algo_name=algo,
            )
            self.assertEqual(res["evaluations"], 15000)
            self.assertLess(res["best_score"], res["initial_best"] * 0.05)


class TestPairedSeedingAndRunners(unittest.TestCase):
    def test_shared_x0_sha256_and_initial_best_across_all_algorithms(self):
        dim = 8
        pop = 20
        budget = 400
        algos = tuple(ALL_COMPARATORS_CEC2011) + ("Sep-CMA-ES",)
        results = [
            run_paired_trial(
                suite_tag="unit_pair_check",
                problem_name="sphere8",
                obj_func=_sphere,
                dim=dim,
                lb=-10.0,
                ub=10.0,
                pop_size=pop,
                budget=budget,
                seed=7,
                algo_name=algo,
            )
            for algo in algos
        ]
        shas = {r["x0_sha256"] for r in results}
        self.assertEqual(len(shas), 1, "All algorithms must share identical X0 SHA-256")

        pop_algos = [r for r in results if r["algorithm"] not in ("CMA-ES", "Sep-CMA-ES")]
        init_bests = [r["initial_best"] for r in pop_algos]
        self.assertLess(max(init_bests) - min(init_bests), 1e-12)
        for r in results:
            self.assertEqual(r["evaluations"], budget)
            self.assertEqual(r["status"], "budget_reached")

    def test_shade_handles_inf_to_finite_transitions_without_nan(self):
        from hppso.algorithms.shade import SHADE

        def _obj_with_inf(x):
            x_arr = np.asarray(x, dtype=np.float64)
            if x_arr[0] > 0.0:
                return float("inf")
            return float(np.sum(x_arr**2))

        np.random.seed(12)
        opt = SHADE(_obj_with_inf, [(-5.0, 5.0)] * 4, num_individuals=12, max_iterations=20, H=10)
        _, best, hist = opt.optimize()
        self.assertEqual(len(hist), 20)
        self.assertTrue(np.all(np.isfinite(opt.M_CR)))
        self.assertTrue(np.all(np.isfinite(opt.M_F)))
        self.assertTrue(np.isfinite(best))

    def test_batch_evaluator_30_math_and_t20_parity_plus_partial_budget(self):
        from hppso.benchmarks.batch_eval_r2 import make_batch_evaluator
        from hppso.benchmarks.cec2011_r2 import evaluate_t20_fixed, evaluate_t20_fixed_batch
        from hppso.benchmarks.suite import build_benchmark_suite

        rng = np.random.default_rng(2026)
        probs = build_benchmark_suite(12, michalewicz_dimension=None, additional_seed=42)
        for p in probs:
            lb, ub = p["bounds"]
            X = rng.uniform(lb, ub, size=(8, p["dimension"]))
            y_scalar = np.array([p["function"](row) for row in X], dtype=np.float64)
            bf = make_batch_evaluator(p)
            y_batch = bf(X)
            rel = float(np.max(np.abs(y_scalar - y_batch) / np.maximum(1.0, np.abs(y_scalar))))
            self.assertLess(rel, 1e-11, f"Batch mismatch on {p['name']}: rel={rel}")

        X20 = rng.uniform(5.0, 20.0, size=(10, 96))
        y20_s = np.array([evaluate_t20_fixed(r) for r in X20], dtype=np.float64)
        y20_b = evaluate_t20_fixed_batch(X20)
        rel20 = float(np.max(np.abs(y20_s - y20_b) / np.maximum(1.0, np.abs(y20_s))))
        self.assertLess(rel20, 1e-12)

        # Verify batch evaluation produces identical final results to scalar evaluation on partial final batch
        p0 = probs[0]
        r_scalar = run_paired_trial(
            "batch_eq", p0["name"], p0["function"], 12, *p0["bounds"], 20, 213, 1, "HPPSO", batch_func=None
        )
        r_batch = run_paired_trial(
            "batch_eq",
            p0["name"],
            p0["function"],
            12,
            *p0["bounds"],
            20,
            213,
            1,
            "HPPSO",
            batch_func=make_batch_evaluator(p0),
        )
        self.assertEqual(r_scalar["evaluations"], 213)
        self.assertEqual(r_batch["evaluations"], 213)
        self.assertAlmostEqual(r_scalar["best_score"], r_batch["best_score"], places=10)

    def test_reflect_bounds_sparse_parity(self):
        from hppso.algorithms._pso_bounds import reflect_bounds

        def _reflect_ref(positions, velocities, lower, upper):
            width = upper - lower
            fixed = width == 0
            safe_width = np.where(fixed, 1.0, width)
            outside = (positions < lower) | (positions > upper)
            phase = np.remainder(positions - lower, 2 * safe_width)
            folded = lower + np.minimum(phase, 2 * safe_width - phase)
            positions[:] = np.where(outside, folded, positions)
            velocities[outside & (phase >= safe_width)] *= -1
            positions[:, fixed] = lower[fixed]
            velocities[:, fixed] = 0

        rng = np.random.default_rng(77)
        lower = np.array([-5.0, -2.0, 3.0, 0.0, -10.0, 1.5], dtype=np.float64)
        upper = np.array([5.0, 4.0, 3.0, 1.0, -1.0, 1.5], dtype=np.float64)  # cols 2, 5 are fixed

        # 1. All inside bounds
        p_in = rng.uniform(lower, upper, size=(20, 6))
        v_in = rng.normal(size=(20, 6))
        p_ref, v_ref = p_in.copy(), v_in.copy()
        _reflect_ref(p_ref, v_ref, lower, upper)
        reflect_bounds(p_in, v_in, lower, upper)
        self.assertTrue(np.array_equal(p_in, p_ref))
        self.assertTrue(np.array_equal(v_in, v_ref))

        # 2. Mixed inside, exact boundary, single-bounce, and multi-bounce overshoots + fixed dims
        p_mix = rng.normal(scale=12.0, size=(50, 6))
        p_mix[0] = lower
        p_mix[1] = upper
        p_mix[2, 0] = lower[0] - 23.7
        p_mix[3, 1] = upper[1] + 19.3
        v_mix = rng.normal(scale=3.0, size=(50, 6))
        p_ref, v_ref = p_mix.copy(), v_mix.copy()
        _reflect_ref(p_ref, v_ref, lower, upper)
        reflect_bounds(p_mix, v_mix, lower, upper)
        self.assertTrue(np.array_equal(p_mix, p_ref))
        self.assertTrue(np.array_equal(v_mix, v_ref))


if __name__ == "__main__":
    unittest.main()
