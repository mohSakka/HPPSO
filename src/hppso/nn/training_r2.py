"""Validation-based model selection, CV partitioning, multi-target metrics, and wall-clock GD (R2-C12, R2-C13)."""

from __future__ import annotations

import time
from typing import Iterable

import numpy as np
from scipy.special import log_softmax
from sklearn import datasets
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from hppso.experiments.train_neural_network import DATASETS, OPENML, SUBSAMPLE_SEED, layer_parameter_counts, layer_widths, load_openml
from hppso.nn.magd import SETTINGS as MAGD_SETTINGS
from hppso.nn.simple_mlp import SimpleNeuralNetwork
from hppso.nn.training import BudgetReached, loss_and_gradient

LINNERUD_TARGETS = ("Weight", "Waist", "Pulse")


class ValidationTrackingOracle:
    """Training oracle that evaluates validation checkpoints outside the FE budget and isolates test data."""

    def __init__(
        self,
        network: SimpleNeuralNetwork,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        classification: bool,
        *,
        budget: int | None = None,
        wall_clock_limit: float | None = None,
        val_check_interval: int = 30,
        snapshot_fractions: Iterable[float] = (),
    ):
        self.network = network
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.classification = bool(classification)
        self.budget = None if budget is None else int(budget)
        self.wall_clock_limit = None if wall_clock_limit is None else float(wall_clock_limit)
        self.val_check_interval = max(1, int(val_check_interval))

        self.evaluations = 0
        self.gradient_evaluations = 0
        self.best_train_score = float("inf")
        self.best_train_weights: np.ndarray | None = None

        self.best_val_loss = float("inf")
        self.best_val_weights: np.ndarray | None = None
        self.best_val_evals = 0
        self.best_val_wall = 0.0

        self.started = time.perf_counter()
        self.elapsed_wall = 0.0
        self.trace: list[dict] = []

        fracs = sorted(float(f) for f in snapshot_fractions if f > 0.0)
        self._snapshot_fractions = fracs
        self._next_snap_idx = 0
        self.snapshots: list[dict] = []

    def evaluation_progress(self) -> float:
        if self.budget is not None and self.budget > 0:
            return min(1.0, self.evaluations / float(self.budget))
        if self.wall_clock_limit is not None and self.wall_clock_limit > 0:
            return min(1.0, (time.perf_counter() - self.started) / self.wall_clock_limit)
        return 0.0

    def _record_validation_checkpoint(self, elapsed: float) -> None:
        if self.best_train_weights is None:
            return
        # Evaluate current best-on-train candidate weights on validation set (never fed to optimizer!)
        saved = self.network.get_weights_flat().copy()
        try:
            self.network.set_weights_flat(self.best_train_weights)
            val_loss = float(
                loss_and_gradient(self.network, self.X_val, self.y_val, self.classification, gradient=False)
            )
        finally:
            self.network.set_weights_flat(saved)

        if np.isfinite(val_loss) and val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.best_val_weights = self.best_train_weights.copy()
            self.best_val_evals = self.evaluations
            self.best_val_wall = elapsed

        self.trace.append(
            {
                "evaluations": self.evaluations,
                "gradient_evaluations": self.gradient_evaluations,
                "wall_seconds": elapsed,
                "train_loss": self.best_train_score,
                "val_loss": val_loss,
                "best_val_loss": self.best_val_loss,
            }
        )

    def _capture_time_snapshots(self, elapsed: float) -> None:
        if self.wall_clock_limit is None or self.best_val_weights is None:
            return
        while self._next_snap_idx < len(self._snapshot_fractions):
            frac = self._snapshot_fractions[self._next_snap_idx]
            if elapsed >= frac * self.wall_clock_limit:
                self.snapshots.append(
                    {
                        "fraction": frac,
                        "wall_seconds": elapsed,
                        "evaluations": self.evaluations,
                        "gradient_evaluations": self.gradient_evaluations,
                        "train_loss": self.best_train_score,
                        "best_val_loss": self.best_val_loss,
                        "weights": self.best_val_weights.copy(),
                    }
                )
                self._next_snap_idx += 1
            else:
                break

    def finalize(self) -> None:
        self.elapsed_wall = time.perf_counter() - self.started
        self._record_validation_checkpoint(self.elapsed_wall)
        if self.wall_clock_limit is not None and self.best_val_weights is not None:
            # Ensure final fraction snapshot is populated if loop ended just cleanly at limit
            while self._next_snap_idx < len(self._snapshot_fractions):
                frac = self._snapshot_fractions[self._next_snap_idx]
                self.snapshots.append(
                    {
                        "fraction": frac,
                        "wall_seconds": self.elapsed_wall,
                        "evaluations": self.evaluations,
                        "gradient_evaluations": self.gradient_evaluations,
                        "train_loss": self.best_train_score,
                        "best_val_loss": self.best_val_loss,
                        "weights": self.best_val_weights.copy(),
                    }
                )
                self._next_snap_idx += 1

    def _evaluate(self, weights, gradient: bool):
        elapsed_before = time.perf_counter() - self.started
        if self.budget is not None and self.evaluations >= self.budget:
            raise BudgetReached
        if self.wall_clock_limit is not None and self.evaluations >= 1 and elapsed_before >= self.wall_clock_limit:
            raise BudgetReached

        w_arr = np.asarray(weights, dtype=np.float64)
        self.evaluations += 1
        self.gradient_evaluations += int(gradient)
        self.network.set_weights_flat(w_arr)
        result = loss_and_gradient(self.network, self.X_train, self.y_train, self.classification, gradient=gradient)
        score = float(result[0] if gradient else result)
        if np.isfinite(score) and score < self.best_train_score:
            self.best_train_score = score
            self.best_train_weights = w_arr.copy()

        elapsed_after = time.perf_counter() - self.started
        self.elapsed_wall = elapsed_after

        if self.evaluations % self.val_check_interval == 0 or (
            self.budget is not None and self.evaluations == self.budget
        ):
            self._record_validation_checkpoint(elapsed_after)

        self._capture_time_snapshots(elapsed_after)

        if self.budget is not None and self.evaluations >= self.budget:
            raise BudgetReached
        if self.wall_clock_limit is not None and elapsed_after >= self.wall_clock_limit:
            raise BudgetReached

        if gradient:
            return result
        return score if np.isfinite(score) else float("inf")

    def __call__(self, weights):
        return self._evaluate(weights, False)

    def value_and_grad(self, weights):
        return self._evaluate(weights, True)


def predictive_metrics_r2(
    network: SimpleNeuralNetwork,
    X: np.ndarray,
    y: np.ndarray,
    target_scaler: StandardScaler | None,
    *,
    target_names: tuple[str, ...] | None = None,
) -> dict[str, float]:
    """Compute held-out classification or regression metrics (with per-target & standardized RMSE)."""
    output = network.forward(X)
    if target_scaler is None:
        labels = y.argmax(axis=1)
        predicted = output.argmax(axis=1)
        return {
            "cross_entropy": float(-np.sum(y * log_softmax(output, axis=1)) / len(X)),
            "accuracy": float(accuracy_score(labels, predicted)),
            "macro_f1": float(
                f1_score(labels, predicted, labels=np.arange(y.shape[1]), average="macro", zero_division=0)
            ),
        }

    err_std = output - y
    rmse_std_mean = float(np.mean(np.sqrt(np.mean(err_std**2, axis=0))))

    y_hat_raw = target_scaler.inverse_transform(output)
    y_true_raw = target_scaler.inverse_transform(y)
    error = y_hat_raw - y_true_raw

    out: dict[str, float] = {
        "mse": float(np.mean(error**2)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "rmse_standardized_mean": rmse_std_mean,
    }
    n_targets = error.shape[1]
    if n_targets > 1:
        names = target_names if (target_names is not None and len(target_names) == n_targets) else tuple(
            f"t{j}" for j in range(n_targets)
        )
        per_rmse = np.sqrt(np.mean(error**2, axis=0))
        per_mae = np.mean(np.abs(error), axis=0)
        per_std_rmse = np.sqrt(np.mean(err_std**2, axis=0))
        for j, tname in enumerate(names):
            out[f"rmse_{tname}"] = float(per_rmse[j])
            out[f"mae_{tname}"] = float(per_mae[j])
            out[f"rmse_std_{tname}"] = float(per_std_rmse[j])
    return out


def adam_r2(
    oracle: ValidationTrackingOracle,
    lower: np.ndarray,
    upper: np.ndarray,
    seed: int,
    *,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    initial_weights: np.ndarray | None = None,
) -> None:
    """Full-batch Adam stopping strictly via BudgetReached from oracle."""
    if initial_weights is not None:
        weights = np.asarray(initial_weights, dtype=np.float64).copy()
    else:
        weights = np.random.default_rng(seed).uniform(lower, upper)
    m = np.zeros_like(weights)
    v = np.zeros_like(weights)
    step = 0
    while True:
        step += 1
        _, grad = oracle.value_and_grad(weights)
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad**2)
        m_hat = m / (1.0 - (beta1**step))
        v_hat = v / (1.0 - (beta2**step))
        update = m_hat / (np.sqrt(v_hat) + eps)
        weights = np.clip(weights - lr * update, lower, upper)


def magd_r2(
    oracle: ValidationTrackingOracle,
    lower: np.ndarray,
    upper: np.ndarray,
    population: int,
    seed: int,
    *,
    initial_positions: np.ndarray | None = None,
) -> None:
    """Full-batch MAGD matching hppso.nn.magd stopping strictly via BudgetReached."""
    if initial_positions is not None:
        agents = np.asarray(initial_positions, dtype=np.float64).copy()
    else:
        agents = np.random.RandomState(seed).uniform(lower, upper, size=(population, len(lower)))
    momentum = np.zeros_like(agents)
    variance = np.zeros_like(agents)
    window = MAGD_SETTINGS["convergence_window"]
    history = np.zeros((len(agents), window))
    beta1, beta2 = MAGD_SETTINGS["beta1"], MAGD_SETTINGS["beta2"]

    def evaluate(positions):
        scores, gradients = zip(*(oracle.value_and_grad(agent) for agent in positions))
        return np.asarray(scores), np.stack(gradients)

    _, gradients = evaluate(agents)
    epoch = 0
    while True:
        epoch += 1
        norms = np.linalg.norm(gradients, axis=1, keepdims=True)
        clip = MAGD_SETTINGS["gradient_clip_norm"]
        gradients *= clip / np.maximum(clip, norms)
        momentum = beta1 * momentum + (1.0 - beta1) * gradients
        variance = beta2 * variance + (1.0 - beta2) * (gradients**2)
        corrected_m = momentum / (1.0 - (beta1**epoch))
        corrected_v = variance / (1.0 - (beta2**epoch))
        step = MAGD_SETTINGS["learning_rate"] * corrected_m / (np.sqrt(corrected_v) + MAGD_SETTINGS["epsilon"])
        np.clip(agents - step, lower, upper, out=agents)
        scores, gradients = evaluate(agents)

        keep = np.ones(len(agents), dtype=bool)
        if epoch > window and len(agents) > 1:
            converged = np.all(np.abs(history - scores[:, None]) < MAGD_SETTINGS["convergence_tolerance"], axis=1)
            keep &= ~(converged & (scores > scores.min()))
        if epoch % MAGD_SETTINGS["reduction_interval"] == 0 and keep.sum() > 1:
            keep &= ~(scores > scores[keep].mean())

        history = np.roll(history, -1, axis=1)
        history[:, -1] = scores
        if not keep.all():
            agents, momentum, variance = agents[keep], momentum[keep], variance[keep]
            gradients, history = gradients[keep], history[keep]


def _load_raw_dataset(name: str, sample_cap: int = 2000):
    _, task, samples, inputs, outputs = DATASETS[name]
    if name in OPENML:
        X, y = load_openml(OPENML[name])
        X = X.to_numpy(dtype=float)
        y = y.to_numpy()
    else:
        loader = datasets.fetch_california_housing if name == "california_housing" else getattr(datasets, f"load_{name}")
        X, y = loader(return_X_y=True)

    original_samples = 20640 if name == "california_housing" else samples
    if X.shape != (original_samples, inputs):
        raise ValueError(f"{name} shape {X.shape} != expected ({original_samples}, {inputs})")
    samples = min(samples, sample_cap) if sample_cap is not None else samples
    source_rows = np.arange(original_samples)
    if samples < original_samples:
        source_rows = np.random.default_rng(SUBSAMPLE_SEED).permutation(original_samples)[:samples]
        X, y = X[source_rows], y[source_rows]

    classification = task == "Classification"
    labels = np.asarray(y).reshape(-1) if classification else None
    if classification:
        _, indices = np.unique(labels, return_inverse=True)
        y = np.eye(outputs)[indices]
    else:
        y = np.asarray(y, dtype=float).reshape(len(X), -1)

    return X, y, labels, classification, source_rows


def _fit_and_transform_split(X, y, train_idx, val_idx, test_idx, source_rows, classification: bool):
    # Guarantee strict pairwise disjointness of splits before any fitting
    tr_s, va_s, te_s = set(map(int, train_idx)), set(map(int, val_idx)), set(map(int, test_idx))
    assert not (tr_s & va_s) and not (tr_s & te_s) and not (va_s & te_s), "Data split leakage!"

    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(X[train_idx])
    scaler = StandardScaler().fit(imputer.transform(X[train_idx]))
    target_scaler = None if classification else StandardScaler().fit(y[train_idx])

    partitions = {}
    split_rows = {}
    for key, idx in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        if len(idx) == 0:
            partitions[key] = (np.empty((0, X.shape[1]), dtype=float), np.empty((0, y.shape[1]), dtype=float))
            split_rows[key] = []
            continue
        feats = scaler.transform(imputer.transform(X[idx]))
        targs = y[idx] if classification else target_scaler.transform(y[idx])
        partitions[key] = (feats, targs)
        split_rows[key] = source_rows[idx].tolist()
    return partitions, target_scaler, split_rows


def load_partitions_split(name: str, split_seed: int, sample_cap: int = 2000):
    """Build 60/20/20 stratified train/val/test split for a specific outer split_seed."""
    X, y, labels, classification, source_rows = _load_raw_dataset(name, sample_cap=sample_cap)
    all_idx = np.arange(len(X))
    train_idx, held_out = train_test_split(
        all_idx, test_size=0.4, random_state=int(split_seed), stratify=labels
    )
    val_idx, test_idx = train_test_split(
        held_out,
        test_size=0.5,
        random_state=int(split_seed),
        stratify=labels[held_out] if classification else None,
    )
    return _fit_and_transform_split(X, y, train_idx, val_idx, test_idx, source_rows, classification)


def load_linnerud_cv_splits(n_splits: int = 5, n_repeats: int = 5, random_state: int = 42) -> list[dict]:
    """Generate 5x5 repeated CV outer test folds (4 test rows each; 12 train / 4 val) for Linnerud."""
    X, y, _, classification, source_rows = _load_raw_dataset("linnerud", sample_cap=2000)
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    folds = []
    for fold_global_idx, (train_val_idx, test_idx) in enumerate(rkf.split(X)):
        repeat_idx = fold_global_idx // n_splits
        fold_idx = fold_global_idx % n_splits
        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=4, random_state=1000 + fold_global_idx
        )
        partitions, target_scaler, split_rows = _fit_and_transform_split(
            X, y, train_idx, val_idx, test_idx, source_rows, classification
        )
        folds.append(
            {
                "split_id": fold_global_idx,
                "repeat_idx": repeat_idx,
                "fold_idx": fold_idx,
                "partitions": partitions,
                "target_scaler": target_scaler,
                "split_rows": split_rows,
            }
        )
    return folds
