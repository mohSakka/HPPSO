"""Heterogeneous Comprehensive Learning PSO (HCLPSO; Lynn & Suganthan, 2015)."""

from __future__ import annotations

import numpy as np

from ._pso_bounds import reflect_bounds, velocity_limit


class HCLPSO:
    """HCLPSO following Lynn & Suganthan (2015) Swarm Evol. Comput. 24:11-24 [25]."""

    def __init__(
        self,
        objective_function,
        bounds,
        num_particles: int,
        max_iterations: int,
        *,
        explore_ratio: float = 0.375,
        refresh_gap: int = 5,
        w_max: float = 0.99,
        w_min: float = 0.20,
        v_max: float | np.ndarray | None = None,
        initial_positions: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ):
        self.objective_function = objective_function
        self.bounds = bounds
        self.num_particles = int(num_particles)
        self.max_iterations = int(max_iterations)
        self.explore_ratio = float(explore_ratio)
        self.refresh_gap = int(refresh_gap)
        self.w_max = float(w_max)
        self.w_min = float(w_min)
        self.rng = rng if rng is not None else np.random.default_rng()

        self.dimension = len(bounds)
        bounds_array = np.asarray(bounds, dtype=np.float64)
        self.lower_bounds = bounds_array[:, 0].copy()
        self.upper_bounds = bounds_array[:, 1].copy()
        self.v_limit = velocity_limit(self.lower_bounds, self.upper_bounds, v_max)

        n = self.num_particles
        self.n1 = min(max(2, int(np.floor(self.explore_ratio * n))), max(2, n - 2)) if n >= 4 else max(1, n // 2)
        self.n2 = n - self.n1

        if initial_positions is not None:
            self.positions = np.asarray(initial_positions, dtype=np.float64).copy()
            if self.positions.shape != (n, self.dimension):
                raise ValueError(f"initial_positions shape {self.positions.shape} != {(n, self.dimension)}")
        else:
            self.positions = self.rng.uniform(self.lower_bounds, self.upper_bounds, size=(n, self.dimension))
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

        # Learning probabilities Eq. (5) of Lynn & Suganthan (2015)
        if n > 1:
            t = np.arange(n, dtype=np.float64) / (n - 1)
            self.pc = 0.0 + 0.25 * (np.exp(10.0 * t) - 1.0) / (np.exp(10.0) - 1.0)
        else:
            self.pc = np.array([0.0], dtype=np.float64)

        self.stagnation_counters = np.zeros(n, dtype=int)
        self.exemplars = np.empty((n, self.dimension), dtype=int)
        for i in range(n):
            self._assign_exemplars(i)

    def _assign_exemplars(self, i: int) -> None:
        """Subswarm 1 learns strictly from subswarm 1; subswarm 2 learns from full swarm."""
        pool_size = self.n1 if i < self.n1 else self.num_particles
        d = self.dimension
        if pool_size <= 1:
            self.exemplars[i, :] = i
            return
        learn_mask = self.rng.random(d) < self.pc[i]
        ex = np.full(d, i, dtype=int)
        k_count = int(np.sum(learn_mask))
        if k_count > 0:
            c1 = self.rng.integers(0, pool_size - 1, size=k_count)
            c1 += c1 >= i
            if pool_size > 2:
                c2 = self.rng.integers(0, pool_size - 2, size=k_count)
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
            peer = int(self.rng.integers(0, pool_size - 1))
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
            k_explore = 3.0 - 1.5 * frac
            c1_exploit = 2.5 - 2.0 * frac
            c2_exploit = 0.5 + 2.0 * frac

            for i in range(self.num_particles):
                if self.stagnation_counters[i] >= self.refresh_gap:
                    self._assign_exemplars(i)
                    self.stagnation_counters[i] = 0

            pbest_ex = self.personal_best_positions[self.exemplars, dim_idx]

            # Subswarm 1: exploration (CL exemplar only, no g_best attraction)
            if self.n1 > 0:
                r_exp = self.rng.random((self.n1, self.dimension))
                self.velocities[: self.n1] = (
                    w * self.velocities[: self.n1]
                    + k_explore * r_exp * (pbest_ex[: self.n1] - self.positions[: self.n1])
                )

            # Subswarm 2: exploitation (CL exemplar + g_best with TVAC c1, c2)
            if self.n2 > 0:
                r1 = self.rng.random((self.n2, self.dimension))
                r2 = self.rng.random((self.n2, self.dimension))
                self.velocities[self.n1 :] = (
                    w * self.velocities[self.n1 :]
                    + c1_exploit * r1 * (pbest_ex[self.n1 :] - self.positions[self.n1 :])
                    + c2_exploit * r2 * (self.global_best_position - self.positions[self.n1 :])
                )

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
