"""Circle Search Algorithm (CSA)."""

from __future__ import annotations

import numpy as np


class CSA:
    def __init__(
        self,
        objective_function,
        bounds,
        num_individuals: int,
        max_iterations: int,
        c: float = 0.8,
        initial_positions: np.ndarray | None = None,
    ):
        self.objective_function = objective_function
        self.bounds = bounds
        self.num_individuals = num_individuals
        self.max_iterations = max_iterations
        self.c = c
        self.dimension = len(bounds)

        bounds_array = np.array(bounds)
        self.lower_bounds = bounds_array[:, 0]
        self.upper_bounds = bounds_array[:, 1]

        if initial_positions is not None:
            self.positions = np.asarray(initial_positions, dtype=float).copy()
        else:
            self.positions = np.random.uniform(
                self.lower_bounds, self.upper_bounds, size=(self.num_individuals, self.dimension)
            )
        eval_batch = getattr(self.objective_function, "eval_batch", None)
        if eval_batch is not None:
            self.fitness = np.asarray(eval_batch(self.positions), dtype=float)
        else:
            self.fitness = np.array([self.objective_function(p) for p in self.positions])

        self.global_best_fitness = float(np.min(self.fitness))
        self.global_best_position = np.copy(self.positions[np.argmin(self.fitness)])

    def optimize(self):
        history = []

        for iteration in range(1, self.max_iterations + 1):
            progress = getattr(self.objective_function, "evaluation_progress", None)
            fraction = progress() if progress is not None else iteration / self.max_iterations
            a = np.pi - np.pi * fraction ** 2
            p = 1 - 0.9 * fraction ** 0.5
            w = a * np.random.rand() - a
            rand_tan = np.random.rand(self.num_individuals, self.dimension)
            diff = self.global_best_position - self.positions

            if fraction > self.c:
                self.positions = self.global_best_position + diff * np.tan(w * rand_tan)
            else:
                self.positions = self.global_best_position - diff * np.tan(w * p)

            self.positions = np.clip(self.positions, self.lower_bounds, self.upper_bounds)
            eval_batch = getattr(self.objective_function, "eval_batch", None)
            if eval_batch is not None:
                self.fitness = np.asarray(eval_batch(self.positions), dtype=float)
            else:
                self.fitness = np.array([self.objective_function(p) for p in self.positions])

            min_idx = int(np.argmin(self.fitness))
            min_score = self.fitness[min_idx]
            if min_score < self.global_best_fitness:
                self.global_best_fitness = float(min_score)
                self.global_best_position = np.copy(self.positions[min_idx])

            history.append(self.global_best_fitness)

        return self.global_best_position, self.global_best_fitness, history
