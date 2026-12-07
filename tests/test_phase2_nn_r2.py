"""Unit tests for Phase 2 NN validation selection, Linnerud CV, and wall-clock GD."""

from __future__ import annotations

import unittest
import numpy as np
from sklearn.preprocessing import StandardScaler

from hppso.experiments.runners_r2 import BudgetReachedR2
from hppso.nn.simple_mlp import SimpleNeuralNetwork
from hppso.nn.training import BudgetReached
from hppso.nn.training_r2 import (
    LINNERUD_TARGETS,
    ValidationTrackingOracle,
    adam_r2,
    load_linnerud_cv_splits,
    load_partitions_split,
    magd_r2,
    predictive_metrics_r2,
)


class TestPhase2NNGuardrails(unittest.TestCase):
    def test_validation_oracle_isolates_test_and_selects_min_val(self):
        rng = np.random.default_rng(123)
        X_tr = rng.normal(size=(20, 4))
        y_tr = np.sum(X_tr[:, :2], axis=1, keepdims=True)
        X_va = rng.normal(size=(15, 4))
        y_va = -y_tr[:15]  # Contrived validation shift so val min differs from train min

        net = SimpleNeuralNetwork(4, 2, 1, 1)
        dim = len(net.get_weights_flat())
        oracle = ValidationTrackingOracle(
            net, X_tr, y_tr, X_va, y_va, classification=False, budget=300, val_check_interval=30
        )
        lo = np.full(dim, -2.0)
        hi = np.full(dim, 2.0)
        try:
            adam_r2(oracle, lo, hi, seed=0, lr=0.05)
        except BudgetReached:
            pass
        oracle.finalize()

        self.assertEqual(oracle.evaluations, 300)
        self.assertEqual(oracle.gradient_evaluations, 300)
        self.assertIsNotNone(oracle.best_val_weights)
        # best_val_loss must equal minimum validation loss recorded in trace
        trace_vals = [row["val_loss"] for row in oracle.trace]
        self.assertAlmostEqual(oracle.best_val_loss, min(trace_vals), places=10)

    def test_linnerud_5x5_cv_disjoint_and_full_row_coverage(self):
        folds = load_linnerud_cv_splits(n_splits=5, n_repeats=5, random_state=42)
        self.assertEqual(len(folds), 25)
        counts = np.zeros(20, dtype=int)
        for f in folds:
            sr = f["split_rows"]
            tr, va, te = set(sr["train"]), set(sr["validation"]), set(sr["test"])
            self.assertEqual(len(tr), 12)
            self.assertEqual(len(va), 4)
            self.assertEqual(len(te), 4)
            self.assertFalse(tr & va)
            self.assertFalse(tr & te)
            self.assertFalse(va & te)
            self.assertEqual(len(tr | va | te), 20)
            for idx in te:
                counts[idx] += 1
        # Every one of the 20 Linnerud observations appears out-of-fold exactly 5 times
        self.assertTrue(np.all(counts == 5))

    def test_multitarget_metrics_and_disjoint_splits(self):
        parts, scaler, split_rows = load_partitions_split("diabetes", split_seed=101, sample_cap=2000)
        tr, va, te = set(split_rows["train"]), set(split_rows["validation"]), set(split_rows["test"])
        self.assertFalse(tr & va)
        self.assertFalse(tr & te)
        self.assertFalse(va & te)

        # Multi-target regression output check
        rng = np.random.default_rng(7)
        y_raw = rng.uniform(50.0, 200.0, size=(30, 3))
        sc = StandardScaler().fit(y_raw)
        y_std = sc.transform(y_raw)
        net = SimpleNeuralNetwork(4, 2, 1, 3)
        X = rng.normal(size=(30, 4))
        metrics = predictive_metrics_r2(net, X, y_std, sc, target_names=LINNERUD_TARGETS)
        self.assertIn("rmse", metrics)
        self.assertIn("rmse_standardized_mean", metrics)
        for tname in LINNERUD_TARGETS:
            self.assertIn(f"rmse_{tname}", metrics)
            self.assertTrue(np.isfinite(metrics[f"rmse_{tname}"]))

    def test_wall_clock_limit_oracle_for_adam_and_magd(self):
        rng = np.random.default_rng(5)
        X_tr = rng.normal(size=(32, 6))
        y_tr = np.eye(2)[(X_tr[:, 0] > 0).astype(int)]
        X_va = rng.normal(size=(16, 6))
        y_va = np.eye(2)[(X_va[:, 0] > 0).astype(int)]
        net = SimpleNeuralNetwork(6, 4, 2, 2)
        dim = len(net.get_weights_flat())
        lo, hi = np.full(dim, -2.0), np.full(dim, 2.0)

        for fn in (
            lambda o: adam_r2(o, lo, hi, seed=0),
            lambda o: magd_r2(o, lo, hi, population=10, seed=0),
        ):
            oracle = ValidationTrackingOracle(
                net,
                X_tr,
                y_tr,
                X_va,
                y_va,
                classification=True,
                budget=None,
                wall_clock_limit=0.05,
                val_check_interval=20,
                snapshot_fractions=(0.5, 1.0),
            )
            try:
                fn(oracle)
            except BudgetReached:
                pass
            oracle.finalize()
            self.assertGreater(oracle.evaluations, 0)
            self.assertGreaterEqual(oracle.elapsed_wall, 0.045)
            self.assertEqual(len(oracle.snapshots), 2)


if __name__ == "__main__":
    unittest.main()
