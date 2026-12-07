"""Adaptive Particle Swarm Optimization (APSO; Zhan et al., 2009)."""

from __future__ import annotations

import numpy as np

from ._pso_bounds import reflect_bounds, velocity_limit


def _fuzzy_memberships(f: float) -> tuple[float, float, float, float]:
    """Exact piecewise fuzzy memberships (S1=explore, S2=exploit, S3=converge, S4=jump-out)."""
    if f <= 0.4:
        mu1 = 0.0
    elif f <= 0.6:
        mu1 = 5.0 * f - 2.0
    elif f <= 0.7:
        mu1 = 1.0
    elif f <= 0.8:
        mu1 = -10.0 * f + 8.0
    else:
        mu1 = 0.0

    if f <= 0.2:
        mu2 = 0.0
    elif f <= 0.3:
        mu2 = 10.0 * f - 2.0
    elif f <= 0.4:
        mu2 = 1.0
    elif f <= 0.6:
        mu2 = -5.0 * f + 3.0
    else:
        mu2 = 0.0

    if f <= 0.1:
        mu3 = 1.0
    elif f <= 0.3:
        mu3 = -5.0 * f + 1.5
    else:
        mu3 = 0.0

    if f <= 0.7:
        mu4 = 0.0
    elif f <= 0.9:
        mu4 = 5.0 * f - 3.5
    else:
        mu4 = 1.0

    return mu1, mu2, mu3, mu4


class APSO:
    """APSO following Zhan et al. (2009) IEEE TSMC-B 39(6):1362-1381 [52]."""

    _STATE_CYCLE = {
        0: (0, 1, 3, 2),  # S1 -> prefers S1, else S2, etc.
        1: (1, 2, 0, 3),  # S2 -> S2, S3
        2: (2, 3, 0, 1),  # S3 -> S3, S4
        3: (3, 0, 1, 2),  # S4 -> S4, S1
    }

    def __init__(
        self,
        objective_function,
        bounds,
        num_particles: int,
        max_iterations: int,
        *,
        c1: float = 2.0,
        c2: float = 2.0,
        v_max: float | np.ndarray | None = None,
        initial_positions: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ):
        self.objective_function = objective_function
        self.bounds = bounds
        self.num_particles = int(num_particles)
        self.max_iterations = int(max_iterations)
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.rng = rng if rng is not None else np.random.default_rng()

        self.dimension = len(bounds)
        bounds_array = np.asarray(bounds, dtype=np.float64)
        self.lower_bounds = bounds_array[:, 0].copy()
        self.upper_bounds = bounds_array[:, 1].copy()
        self.range = self.upper_bounds - self.lower_bounds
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

        eval_batch = getattr(self.objective_function, "eval_batch", None)
        if eval_batch is not None:
            self.current_scores = np.asarray(eval_batch(self.positions), dtype=np.float64)
        else:
            self.current_scores = np.array([self.objective_function(p) for p in self.positions], dtype=np.float64)
        self.personal_best_positions = self.positions.copy()
        self.personal_best_scores = self.current_scores.copy()

        best_idx = int(np.argmin(self.personal_best_scores))
        self.global_best_score = float(self.personal_best_scores[best_idx])
        self.global_best_position = self.personal_best_positions[best_idx].copy()
        self.state = 0  # Initial state S1 (Exploration)
        self.last_f = 0.5
        self.state_history: list[int] = []

    def _compute_evolutionary_factor(self) -> float:
        if self.num_particles <= 2:
            return 0.5
        sq = np.sum(self.positions * self.positions, axis=1, keepdims=True)
        d2 = np.maximum(0.0, sq + sq.T - 2.0 * (self.positions @ self.positions.T))
        np.fill_diagonal(d2, 0.0)
        d_mean = np.sum(np.sqrt(d2), axis=1) / float(self.num_particles - 1)
        g_idx = int(np.argmin(self.current_scores))
        d_g = float(d_mean[g_idx])
        d_min = float(np.min(d_mean))
        d_max = float(np.max(d_mean))
        if d_max <= d_min:
            return 0.0
        return float(np.clip((d_g - d_min) / (d_max - d_min), 0.0, 1.0))

    def _select_state(self, f: float) -> int:
        mus = _fuzzy_memberships(f)
        # Keep current state if nonzero membership, else advance along transition priority, else argmax
        for candidate in self._STATE_CYCLE[self.state]:
            if mus[candidate] > 0.0:
                return candidate
        return int(np.argmax(mus))

    def _adapt_parameters(self, state: int, f: float) -> float:
        w = 1.0 / (1.0 + 1.5 * np.exp(-2.6 * f))
        d1 = float(self.rng.uniform(0.05, 0.1))
        d2 = float(self.rng.uniform(0.05, 0.1))
        if state == 0:  # S1 Exploration
            self.c1 += d1
            self.c2 -= d2
        elif state == 1:  # S2 Exploitation
            self.c1 += 0.5 * d1
            self.c2 -= 0.5 * d2
        elif state == 2:  # S3 Convergence
            self.c1 += 0.5 * d1
            self.c2 += 0.5 * d2
        else:  # S4 Jumping out
            self.c1 -= d1
            self.c2 += d2

        self.c1 = float(np.clip(self.c1, 1.5, 2.5))
        self.c2 = float(np.clip(self.c2, 1.5, 2.5))
        total = self.c1 + self.c2
        if total > 4.0:
            scale = 4.0 / total
            self.c1 *= scale
            self.c2 *= scale
        elif total < 3.0:
            scale = 3.0 / total
            self.c1 *= scale
            self.c2 *= scale
        return float(w)

    def _elitist_learning(self, progress: float) -> None:
        sigma = 1.0 - 0.9 * progress
        candidate = self.global_best_position.copy()
        d_idx = int(self.rng.integers(0, self.dimension))
        span = float(self.range[d_idx])
        if span > 0.0:
            candidate[d_idx] += span * float(self.rng.normal(0.0, sigma))
            candidate[d_idx] = float(np.clip(candidate[d_idx], self.lower_bounds[d_idx], self.upper_bounds[d_idx]))
        score = float(self.objective_function(candidate))
        if score < self.global_best_score:
            self.global_best_score = score
            self.global_best_position = candidate
        else:
            worst_idx = int(np.argmax(self.current_scores))
            if score < self.current_scores[worst_idx]:
                self.positions[worst_idx] = candidate
                self.current_scores[worst_idx] = score
                if score < self.personal_best_scores[worst_idx]:
                    self.personal_best_scores[worst_idx] = score
                    self.personal_best_positions[worst_idx] = candidate.copy()

    def optimize(self):
        history = []
        progress_fn = getattr(self.objective_function, "evaluation_progress", None)

        for iteration in range(self.max_iterations):
            frac = float(progress_fn()) if progress_fn is not None else (iteration / max(1, self.max_iterations))
            frac = min(max(frac, 0.0), 1.0)

            f = self._compute_evolutionary_factor()
            self.last_f = f
            self.state = self._select_state(f)
            self.state_history.append(self.state)
            w = self._adapt_parameters(self.state, f)

            r1 = self.rng.random((self.num_particles, self.dimension))
            r2 = self.rng.random((self.num_particles, self.dimension))
            self.velocities = (
                w * self.velocities
                + self.c1 * r1 * (self.personal_best_positions - self.positions)
                + self.c2 * r2 * (self.global_best_position - self.positions)
            )
            self.velocities = np.clip(self.velocities, -self.v_limit, self.v_limit)
            self.positions = self.positions + self.velocities
            reflect_bounds(self.positions, self.velocities, self.lower_bounds, self.upper_bounds)

            eval_batch = getattr(self.objective_function, "eval_batch", None)
            if eval_batch is not None:
                self.current_scores = np.asarray(eval_batch(self.positions), dtype=np.float64)
            else:
                self.current_scores = np.array([self.objective_function(p) for p in self.positions], dtype=np.float64)
            improved = self.current_scores < self.personal_best_scores
            self.personal_best_scores[improved] = self.current_scores[improved]
            self.personal_best_positions[improved] = self.positions[improved]

            min_idx = int(np.argmin(self.personal_best_scores))
            if self.personal_best_scores[min_idx] < self.global_best_score:
                self.global_best_score = float(self.personal_best_scores[min_idx])
                self.global_best_position = self.personal_best_positions[min_idx].copy()

            if self.state == 2:
                self._elitist_learning(frac)

            history.append(self.global_best_score)

        return self.global_best_position, self.global_best_score, history
