"""Verified Original Circle Search Algorithm (CSA-Orig; Qais et al., 2022 Eq. 5)."""

from __future__ import annotations

import numpy as np


class CSAOrig:
    """CSA strictly matching Qais et al. (2022) Eq. (5) [32].

    Differs from legacy ``CSA`` (``CSA-Mod``) in three audited respects:
      1. Angle schedule uses iteration progress ``t / T`` rather than FE progress.
      2. Weight ``w = a * rand(n, d) - a`` is sampled per individual & dimension.
      3. Both branches use the ``+`` sign:
         ``X_t + (X_c - X_t) * tan(w * p)`` for ``t/T <= c`` and
         ``X_t + (X_c - X_t) * tan(w * r)`` for ``t/T > c``.
    """

    def __init__(
        self,
        objective_function,
        bounds,
        num_individuals: int,
        max_iterations: int,
        *,
        c: float = 0.8,
        schedule_iterations: int | None = None,
        initial_positions: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ):
        self.objective_function = objective_function
        self.bounds = bounds
        self.num_individuals = int(num_individuals)
        self.max_iterations = int(max_iterations)
        self.schedule_iterations = int(schedule_iterations if schedule_iterations is not None else max_iterations)
        self.c = float(c)
        self.rng = rng if rng is not None else np.random.default_rng()

        self.dimension = len(bounds)
        bounds_array = np.asarray(bounds, dtype=np.float64)
        self.lower_bounds = bounds_array[:, 0].copy()
        self.upper_bounds = bounds_array[:, 1].copy()

        if initial_positions is not None:
            self.positions = np.asarray(initial_positions, dtype=np.float64).copy()
            if self.positions.shape != (self.num_individuals, self.dimension):
                raise ValueError(
                    f"initial_positions shape {self.positions.shape} != {(self.num_individuals, self.dimension)}"
                )
        else:
            self.positions = self.rng.uniform(
                self.lower_bounds, self.upper_bounds, size=(self.num_individuals, self.dimension)
            )
        eval_batch = getattr(self.objective_function, "eval_batch", None)
        if eval_batch is not None:
            self.fitness = np.asarray(eval_batch(self.positions), dtype=np.float64)
        else:
            self.fitness = np.array([self.objective_function(p) for p in self.positions], dtype=np.float64)

        best_idx = int(np.argmin(self.fitness))
        self.global_best_fitness = float(self.fitness[best_idx])
        self.global_best_position = self.positions[best_idx].copy()

    def optimize(self):
        history = []
        denom = max(1, self.schedule_iterations)

        for iteration in range(1, self.max_iterations + 1):
            fraction = min(1.0, iteration / denom)
            a = np.pi - np.pi * (fraction ** 2)
            p = 1.0 - 0.9 * (fraction ** 0.5)
            w = a * self.rng.random((self.num_individuals, self.dimension)) - a
            diff = self.global_best_position - self.positions

            if fraction > self.c:
                rand_tan = self.rng.random((self.num_individuals, self.dimension))
                raw = self.global_best_position + diff * np.tan(w * rand_tan)
            else:
                raw = self.global_best_position + diff * np.tan(w * p)

            non_finite = ~np.isfinite(raw)
            if np.any(non_finite):
                fill = self.rng.uniform(
                    self.lower_bounds, self.upper_bounds, size=(self.num_individuals, self.dimension)
                )
                raw = np.where(non_finite, fill, raw)

            self.positions = np.clip(raw, self.lower_bounds, self.upper_bounds)
            eval_batch = getattr(self.objective_function, "eval_batch", None)
            if eval_batch is not None:
                self.fitness = np.asarray(eval_batch(self.positions), dtype=np.float64)
            else:
                self.fitness = np.array([self.objective_function(p) for p in self.positions], dtype=np.float64)

            min_idx = int(np.argmin(self.fitness))
            min_score = float(self.fitness[min_idx])
            if min_score < self.global_best_fitness:
                self.global_best_fitness = min_score
                self.global_best_position = self.positions[min_idx].copy()

            history.append(self.global_best_fitness)

        return self.global_best_position, self.global_best_fitness, history
