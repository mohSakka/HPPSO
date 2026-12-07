"""Paired initialization and orthogonal per-algorithm RNG streams (R2-C9)."""

from __future__ import annotations

import hashlib
import numpy as np


def stable_id(text: str) -> int:
    """Deterministic unsigned 32-bit integer derived from text (independent of PYTHONHASHSEED)."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def array_sha256(arr: np.ndarray) -> str:
    """Return exact SHA-256 hex digest of a float64 array's contiguous bytes."""
    contiguous = np.ascontiguousarray(arr, dtype=np.float64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def shared_initial_population(
    suite_tag: str,
    problem_name: str,
    seed: int,
    pop_size: int,
    lb,
    ub,
) -> tuple[np.ndarray, str]:
    """Generate shared X^(0)_{f,s} across all algorithms for a (suite, problem, seed).

    Returns (X0, sha256_hex) with shape (pop_size, dim).
    """
    lb_arr = np.asarray(lb, dtype=np.float64)
    ub_arr = np.asarray(ub, dtype=np.float64)
    if lb_arr.ndim != 1 or ub_arr.shape != lb_arr.shape:
        raise ValueError(f"Expected matching 1D bounds, got {lb_arr.shape} and {ub_arr.shape}")
    ss = np.random.SeedSequence([stable_id(suite_tag), stable_id(problem_name), int(seed), 0])
    rng = np.random.default_rng(ss)
    x0 = rng.uniform(lb_arr, ub_arr, size=(int(pop_size), lb_arr.size))
    return x0, array_sha256(x0)


def algorithm_rng(
    suite_tag: str,
    problem_name: str,
    seed: int,
    algo_name: str,
    stream_idx: int = 0,
) -> np.random.Generator:
    """Create an independent per-algorithm RNG stream decoupled from initialization and peers."""
    ss = np.random.SeedSequence(
        [
            stable_id(suite_tag),
            stable_id(problem_name),
            int(seed),
            stable_id(algo_name),
            int(stream_idx) + 1,
        ]
    )
    return np.random.default_rng(ss)
