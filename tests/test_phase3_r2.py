"""Unit tests for Phase 3 statistical helpers (Friedman+Nemenyi CD & R2-C14 analytic scaling)."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hppso.utils.stats_r2 import (  # noqa: E402
    friedman_nemenyi,
    nemenyi_critical_q,
    simultaneous_mutation_probability,
)


class Phase3StatsTests(unittest.TestCase):
    def test_nemenyi_critical_q_matches_demsar_table(self):
        # Demšar (2006) Table 5(a): alpha=0.05 critical q_alpha = studentized_range / sqrt(2)
        self.assertAlmostEqual(nemenyi_critical_q(2, 0.05), 1.960, places=3)
        self.assertAlmostEqual(nemenyi_critical_q(5, 0.05), 2.728, places=3)
        self.assertAlmostEqual(nemenyi_critical_q(10, 0.05), 3.164, places=3)

    def test_friedman_nemenyi_ordering_and_ties(self):
        # Clear ordering across 12 blocks
        data = pd.DataFrame(
            {
                "A": np.linspace(1.0, 2.0, 12),
                "B": np.linspace(5.0, 6.0, 12),
                "C": np.linspace(10.0, 12.0, 12),
                "D": np.linspace(20.0, 22.0, 12),
            }
        )
        res = friedman_nemenyi(data, alpha=0.05)
        self.assertEqual(res["n_blocks"], 12)
        self.assertEqual(res["k_algos"], 4)
        self.assertLess(res["friedman_p"], 1e-4)
        self.assertAlmostEqual(res["mean_ranks"]["A"], 1.0)
        self.assertAlmostEqual(res["mean_ranks"]["D"], 4.0)
        ad_pair = [p for p in res["pairwise"] if {p["algorithm_a"], p["algorithm_b"]} == {"A", "D"}][0]
        self.assertTrue(ad_pair["significant"])
        self.assertLess(ad_pair["p_nemenyi"], 1e-4)

        # Equal columns (complete ties) must not raise
        tied = pd.DataFrame({"A": np.ones(5), "B": np.ones(5), "C": np.ones(5)})
        res_tied = friedman_nemenyi(tied, alpha=0.05)
        self.assertAlmostEqual(res_tied["mean_ranks"]["A"], 2.0)

    def test_simultaneous_mutation_probability_exact(self):
        df = simultaneous_mutation_probability(alphas=(0.05,), q=0.5, dims=(30, 100, 300))
        row30 = df[df["dimension"] == 30].iloc[0]
        self.assertAlmostEqual(row30["log10_joint_prob"], 30.0 * np.log10(0.025), places=10)
        self.assertAlmostEqual(row30["joint_prob_float"], (0.025) ** 30, places=60)
        row100 = df[df["dimension"] == 100].iloc[0]
        self.assertAlmostEqual(row100["log10_joint_prob"], 100.0 * np.log10(0.025), places=10)
        self.assertAlmostEqual(row100["joint_prob_float"], (0.025) ** 100, places=168)
        row300 = df[df["dimension"] == 300].iloc[0]
        self.assertAlmostEqual(row300["log10_joint_prob"], 300.0 * np.log10(0.025), places=10)
        self.assertEqual(row300["joint_prob_float"], 0.0)


if __name__ == "__main__":
    unittest.main()
