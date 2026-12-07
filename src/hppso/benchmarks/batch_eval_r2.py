"""Vectorized row-wise batch evaluators for all 30 Phase 2 Math benchmark functions."""

from __future__ import annotations

from typing import Callable

import numpy as np

from experiments.trait_batch import BatchFunction


def make_batch_evaluator(problem: dict) -> Callable[[np.ndarray], np.ndarray]:
    """Return a row-wise vectorized evaluator f(X_2d) -> 1D float64 array for any of the 30 suite functions."""
    name = problem["name"]
    fn_obj = problem["function"]

    if "shift_vector" in problem:
        shift = np.asarray(problem["shift_vector"], dtype=np.float64)
    elif hasattr(fn_obj, "__self__") and hasattr(fn_obj.__self__, "o"):
        shift = np.asarray(fn_obj.__self__.o, dtype=np.float64)
    elif hasattr(fn_obj, "shift"):
        shift = np.asarray(fn_obj.shift, dtype=np.float64)
    else:
        shift = np.zeros(int(problem["dimension"]), dtype=np.float64)

    d = shift.size

    if name == "f12_styblinski_tang":

        def _eval(x: np.ndarray) -> np.ndarray:
            z = np.clip(np.asarray(x, dtype=np.float64) - shift, -1e75, 1e75)
            return np.asarray(0.5 * np.sum(z**4 - 16.0 * (z**2) + 5.0 * z, axis=-1), dtype=np.float64)

        return _eval

    if name == "f15_happy_cat":

        def _eval(x: np.ndarray) -> np.ndarray:
            z = np.asarray(x, dtype=np.float64) - shift
            z_sq = np.sum(np.clip(z**2, 0.0, 1e300), axis=-1)
            inner = np.abs(z_sq - d)
            return np.asarray((inner**2) ** 0.125 + (0.5 * z_sq + np.sum(z, axis=-1)) / d + 0.5, dtype=np.float64)

        return _eval

    if name == "f16_hgbat":

        def _eval(x: np.ndarray) -> np.ndarray:
            z = np.asarray(x, dtype=np.float64) - shift
            z_sq = np.sum(np.clip(z**2, 0.0, 1e300), axis=-1)
            z_sum = np.sum(z, axis=-1)
            inner = np.clip(np.abs(z_sq**2 - z_sum**2), 0.0, 1e150)
            return np.asarray((inner**2) ** 0.25 + (0.5 * z_sq + z_sum) / d + 0.5, dtype=np.float64)

        return _eval

    if name == "f20_zakharov_2":

        def _eval(x: np.ndarray) -> np.ndarray:
            z = np.asarray(x, dtype=np.float64) - shift
            sum_abs = np.clip(np.sum(np.abs(z), axis=-1), 0.0, 1e150)
            exp_term = np.exp(np.clip(np.sum(np.sin(z**2), axis=-1), -700.0, 700.0))
            return np.asarray(sum_abs * exp_term, dtype=np.float64)

        return _eval

    # Ensure shift_vector is present for BatchFunction
    if "shift_vector" not in problem:
        problem = dict(problem, shift_vector=shift.tolist())
    bf = BatchFunction(problem)

    def _eval_bf(x: np.ndarray) -> np.ndarray:
        return np.asarray(bf(np.asarray(x, dtype=np.float64)), dtype=np.float64)

    return _eval_bf
