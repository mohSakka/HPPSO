"""Unit tests for Phase 1 mechanistic controls, seeding, factorial, diversity, and stats (R2-C1..C3, C9..C11)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments.trait_functions import trait_suite
from hppso.algorithms.diversity_r2 import (
    ATTAINABLE_STATES_LEGACY,
    classify_common4_states,
    entropy_and_gini_simpson,
    run_diversity_trial,
)
from hppso.algorithms.mechanistic_controls import (
    ControlSpec,
    build_exp01_specs,
    build_exp02_specs,
    build_exp03_specs,
    run_control_arm,
)
from hppso.utils.factorial_r2 import normalize_factorial_block
from hppso.utils.seeding import algorithm_rng, shared_initial_population
from hppso.utils.stats_r2 import (
    exact_signed_rank,
    hodges_lehmann_ci,
    holm_adjust,
    rank_biserial,
    vargha_delaney_a12,
)
from experiments.trait_interactions import factorial_contrasts


class Phase1Tests(unittest.TestCase):
    def test_shared_initial_population_and_orthogonal_streams(self):
        lb = np.full(10, -5.0)
        ub = np.full(10, 5.0)
        x0_a, sha_a = shared_initial_population("phase1", "f1_sphere", 7, 20, lb, ub)
        x0_b, sha_b = shared_initial_population("phase1", "f1_sphere", 7, 20, lb, ub)
        _, sha_diff = shared_initial_population("phase1", "f1_sphere", 8, 20, lb, ub)
        self.assertEqual(sha_a, sha_b)
        np.testing.assert_array_equal(x0_a, x0_b)
        self.assertNotEqual(sha_a, sha_diff)

        g1 = algorithm_rng("phase1", "f1_sphere", 7, "PSO_Acc2", 0).random(5)
        g2 = algorithm_rng("phase1", "f1_sphere", 7, "HPPSO_Acc2", 0).random(5)
        self.assertFalse(np.allclose(g1, g2))

    def test_exp01_exp02_exp03_spec_invariants(self):
        s1 = {s.name: s for s in build_exp01_specs()}
        self.assertEqual(len(s1), 38)
        self.assertEqual(s1["PSO_Acc2"].c1 + s1["PSO_Acc2"].c2, 2.0)
        self.assertEqual(s1["HPPSO_Acc4"].c1, 4.0)
        self.assertEqual(s1["HPPSO_Acc4"].c2, 4.0)
        # In decoupled T2 factorial, conf=OFF has c1+c2=2 (1+1), conf=ON has c1=c2=2 (weighted sum=2)
        self.assertEqual(s1["Fact_T2_m00"].c1, 1.0)
        self.assertEqual(s1["Fact_T2_m02"].c1, 2.0)
        self.assertTrue(s1["Fact_T2_m02"].use_conformity)
        # In decoupled T4 factorial, conf=OFF has c1+c2=4 (2+2), conf=ON has c1=c2=4 (weighted sum=4)
        self.assertEqual(s1["Fact_T4_m00"].c1, 2.0)
        self.assertEqual(s1["Fact_T4_m02"].c1, 4.0)

        s2 = {s.name: s for s in build_exp02_specs()}
        self.assertEqual(len(s2), 16)
        self.assertEqual(s2["Mut_Curio_Ind"].alpha_mut * 0.5, s2["Mut_Coord_Fixed025"].mut_fixed_p)
        self.assertEqual(s2["Mut_Particle_MatchedScale"].eta, 0.001)
        self.assertEqual(s2["Mut_PSOm_Orig"].eta, 0.1)

        s3 = {s.name: s for s in build_exp03_specs()}
        self.assertEqual(len(s3), 15)

    def test_control_arm_shared_x0_budget_and_matched_openness_rate(self):
        prob = trait_suite(10, 42)["f1_sphere"]
        s_worse = ControlSpec(name="HPPSO_WorsePbest", c1=2.0, c2=2.0, use_conformity=True,
                              inertia_mode="ind_persist", use_curiosity=True, mutation_mode="coord_ind",
                              use_openness=True, openness_rule="worse", reinitialize=True)
        s_match = ControlSpec(name="HPPSO_RandomMatchedPbest", c1=2.0, c2=2.0, use_conformity=True,
                              inertia_mode="ind_persist", use_curiosity=True, mutation_mode="coord_ind",
                              use_openness=True, openness_rule="random_matched", reinitialize=True)
        r1 = run_control_arm(prob, s_worse, seed=3, pop_size=20, budget=500, suite_tag="unit_test")
        r2 = run_control_arm(
            prob, s_match, seed=3, pop_size=20, budget=500, suite_tag="unit_test",
            matched_fire_rates=r1["per_iter_fire_rates"],
        )
        self.assertEqual(r1["evaluations"], 500)
        self.assertEqual(r2["evaluations"], 500)
        self.assertEqual(r1["x0_sha256"], r2["x0_sha256"])
        self.assertEqual(r1["initial_best"], r2["initial_best"])
        self.assertGreater(r1["open_attempts"], 0)
        self.assertAlmostEqual(r1["realized_fire_rate"], r2["realized_fire_rate"], delta=0.15)

    def test_shift_invariance_of_factorial_normalizations(self):
        rng = np.random.default_rng(11)
        final = rng.uniform(10.0, 50.0, size=(8, 16))
        init = np.full((8, 16), 100.0)
        shifted_final = final + 1e6
        shifted_init = init + 1e6
        for method in ("minmax_01", "zscore", "rank_01"):
            c_raw = factorial_contrasts(normalize_factorial_block(final, init, method))
            c_shf = factorial_contrasts(normalize_factorial_block(shifted_final, shifted_init, method))
            np.testing.assert_allclose(c_raw, c_shf, rtol=1e-10, atol=1e-10, err_msg=method)

    def test_common4_diversity_bounds_and_normalization(self):
        prob = trait_suite(10, 42)["f25_composition"]
        for algo in ("HPPSO", "PSO_Acc4", "PSO_Acc2"):
            rows = run_diversity_trial(prob, algo, seed=1, pop_size=20, budget=400, suite_tag="unit_div")
            self.assertGreater(len(rows), 2)
            for row in rows:
                self.assertLessEqual(row["common4_H"], np.log(4.0) + 1e-12)
                self.assertGreaterEqual(row["common4_J_norm"], 0.0)
                self.assertLessEqual(row["common4_J_norm"], 1.0 + 1e-12)
                self.assertGreaterEqual(row["legacy_J_norm"], 0.0)
                self.assertLessEqual(row["legacy_J_norm"], 1.0 + 1e-12)
                self.assertGreaterEqual(row["common4_GS_norm"], 0.0)
                self.assertLessEqual(row["common4_GS_norm"], 1.0 + 1e-12)

        # Synthetic common4 classification test: orthogonal residual vs inertia
        dz = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        d_in = np.array([[2.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
        d_cg = np.zeros_like(dz)
        d_sc = np.zeros_like(dz)
        cats = classify_common4_states(dz, d_in, d_cg, d_sc)
        self.assertEqual(cats.tolist(), [0, 3])
        uniform = entropy_and_gini_simpson(np.array([5, 5, 5, 5]), 4)
        self.assertAlmostEqual(uniform["J_norm"], 1.0, places=12)
        self.assertAlmostEqual(uniform["GS_norm"], 1.0, places=12)

    def test_stats_r2_hl_effect_sizes(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([3.0, 4.0, 5.0, 6.0, 7.0])
        diffs = a - b  # all -2.0
        hl, lo, hi = hodges_lehmann_ci(diffs, n_boot=500, seed=1)
        self.assertAlmostEqual(hl, -2.0)
        self.assertAlmostEqual(lo, -2.0)
        self.assertAlmostEqual(hi, -2.0)
        self.assertAlmostEqual(rank_biserial(diffs), -1.0)
        self.assertGreater(vargha_delaney_a12(a, b), 0.7)
        adj = holm_adjust([0.01, 0.04, 0.03])
        np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])


if __name__ == "__main__":
    unittest.main()
