"""Comprehensive Learning Particle Swarm Optimization (CLPSO; Liang et al., 2006)."""

from __future__ import annotations

import numpy as np

from ._pso_bounds import reflect_bounds, velocity_limit


class CLPSO:
    """CLPSO following Liang et al. (2006) IEEE TEVC 10(3):281-295 [21]."""

    def __init__(
        self,
        objective_function,
        bounds,
        num_particles: int,
        max_iterations: int,
        *,
        c: float = 1.49445,
        w_max: float = 0.9,
        w_min: float = 0.4,
        refresh_gap: int = 7,
        v_max: float | np.ndarray | None = None,
        initial_positions: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ):
        self.objective_function = objective_function
        self.bounds = bounds
        self.num_particles = int(num_particles)
        self.max_iterations = int(max_iterations)
        self.c = float(c)
        self.w_max = float(w_max)
        self.w_min = float(w_min)
        self.refresh_gap = int(refresh_gap)
        self.rng = rng if rng is not None else np.random.default_rng()

        self.dimension = len(bounds)
        bounds_array = np.asarray(bounds, dtype=np.float64)
        self.lower_bounds = bounds_array[:, 0].copy()
        self.upper_bounds = bounds_array[:, 1].copy()
        self.v_limit = velocity_limit(self.lower_bounds, self.upper_bounds, v_max)

        if initial_positions is not None:
            self.positions = np.asarray(initial_positions, dtype=np.float64).copy()
            if self.positions.shape != (self.num_particles, self.dimension):
                raise ValueError(
                    f"initial_positions shape {self.positions.shape} != {(self.num_particles, self.dimension)}"
                )
        else:
            self.positions = self.rng.uniform(
                self.lower_bounds, self.upper_bounds, size=(self.num_particles, self.dimension)
            )
        self.velocities = np.zeros_like(self.positions)

        self.personal_best_positions = self.positions.copy()
        eval_batch = getattr(self.objective_function, "eval_batch", None)
        if eval_batch is not None:
            self.personal_best_scores = np.asarray(eval_batch(self.positions), dtype=np.float64)
        else:
            self.personal_best_scores = np.array([self.objective_function(p) for p in self.positions], dtype=np.float64)

        best_idx = int(np.argmin(self.personal_best_scores))
        self.global_best_score = float(self.personal_best_scores[best_idx])
        self.global_best_position = self.personal_best_positions[best_idx].copy()

        # Learning probabilities Eq. (7) of Liang et al. (2006)
        n = self.num_particles
        if n > 1:
            t = np.arange(n, dtype=np.float64) / (n - 1)
            self.pc = 0.05 + 0.45 * (np.exp(10.0 * t) - 1.0) / (np.exp(10.0) - 1.0)
        else:
            self.pc = np.array([0.05], dtype=np.float64)

        self.stagnation_counters = np.zeros(n, dtype=int)
        self.exemplars = np.empty((n, self.dimension), dtype=int)
        for i in range(n):
            self._assign_exemplars(i)

    def _assign_exemplars(self, i: int) -> None:
        """Assign per-dimension exemplar indices for particle i via 2-tournament."""
        n, d = self.num_particles, self.dimension
        if n <= 1:
            self.exemplars[i, :] = 0
            return
        learn_mask = self.rng.random(d) < self.pc[i]
        ex = np.full(d, i, dtype=int)
        k_count = int(np.sum(learn_mask))
        if k_count > 0:
            c1 = self.rng.integers(0, n - 1, size=k_count)
            c1 += c1 >= i
            if n > 2:
                c2 = self.rng.integers(0, n - 2, size=k_count)
                c2 += c2 >= np.minimum(i, c1)
                c2 += c2 >= np.maximum(i, c1)
            else:
                c2 = c1
            winners = np.where(
                self.personal_best_scores[c1] <= self.personal_best_scores[c2],
                c1,
                c2,
            )
            ex[learn_mask] = winners
        if np.all(ex == i):
            rand_dim = int(self.rng.integers(0, d))
            peer = int(self.rng.integers(0, n - 1))
            if peer >= i:
                peer += 1
            ex[rand_dim] = peer
        self.exemplars[i] = ex

    def optimize(self):
        history = []
        dim_idx = np.arange(self.dimension)[None, :]
        progress_fn = getattr(self.objective_function, "evaluation_progress", None)

        for iteration in range(self.max_iterations):
            frac = float(progress_fn()) if progress_fn is not None else (iteration / max(1, self.max_iterations))
            frac = min(max(frac, 0.0), 1.0)
            w = self.w_max - (self.w_max - self.w_min) * frac

            for i in range(self.num_particles):
                if self.stagnation_counters[i] >= self.refresh_gap:
                    self._assign_exemplars(i)
                    self.stagnation_counters[i] = 0

            pbest_exemplars = self.personal_best_positions[self.exemplars, dim_idx]
            rand_mat = self.rng.random((self.num_particles, self.dimension))
            self.velocities = w * self.velocities + self.c * rand_mat * (pbest_exemplars - self.positions)
            self.velocities = np.clip(self.velocities, -self.v_limit, self.v_limit)
            self.positions = self.positions + self.velocities
            reflect_bounds(self.positions, self.velocities, self.lower_bounds, self.upper_bounds)

            eval_batch = getattr(self.objective_function, "eval_batch", None)
            if eval_batch is not None:
                current_scores = np.asarray(eval_batch(self.positions), dtype=np.float64)
            else:
                current_scores = np.array([self.objective_function(p) for p in self.positions], dtype=np.float64)
            improved = current_scores < self.personal_best_scores
            self.personal_best_scores[improved] = current_scores[improved]
            self.personal_best_positions[improved] = self.positions[improved]

            self.stagnation_counters[improved] = 0
            self.stagnation_counters[~improved] += 1

            min_idx = int(np.argmin(self.personal_best_scores))
            if self.personal_best_scores[min_idx] < self.global_best_score:
                self.global_best_score = float(self.personal_best_scores[min_idx])
                self.global_best_position = self.personal_best_positions[min_idx].copy()

            history.append(self.global_best_score)

        return self.global_best_position, self.global_best_score, history
