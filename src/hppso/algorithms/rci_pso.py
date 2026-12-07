"""Random Contrastive Interaction PSO (RCI-PSO; Yang et al., 2023/2024)."""

from __future__ import annotations

import numpy as np

from ._pso_bounds import reflect_bounds, velocity_limit


class RCI_PSO:
    """Vectorized RCI-PSO following Yang et al. (2023/2024) IEEE TEVC 28(4) [50].

    Uses dynamic random interaction topologies and pairwise contrastive
    dominators (best vs. worst better-performing peer in the sampled neighborhood)
    on current population states without historical pbest/gbest memory in velocity
    updates (retaining a global-best tracker strictly for reporting/return).
    """

    def __init__(
        self,
        objective_function,
        bounds,
        num_particles: int,
        max_iterations: int,
        *,
        phi: float = 0.2,
        ts_min: int | None = None,
        ts_max: int | None = None,
        v_max: float | np.ndarray | None = None,
        initial_positions: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ):
        self.objective_function = objective_function
        self.bounds = bounds
        self.num_particles = int(num_particles)
        self.max_iterations = int(max_iterations)
        self.phi = float(phi)
        self.rng = rng if rng is not None else np.random.default_rng()

        n = self.num_particles
        self.ts_min = max(2, min(n - 1, ts_min if ts_min is not None else max(3, int(0.1 * n))))
        self.ts_max = max(self.ts_min, min(n - 1, ts_max if ts_max is not None else max(5, int(0.5 * n))))

        self.dimension = len(bounds)
        bounds_array = np.asarray(bounds, dtype=np.float64)
        self.lower_bounds = bounds_array[:, 0].copy()
        self.upper_bounds = bounds_array[:, 1].copy()
        self.v_limit = velocity_limit(self.lower_bounds, self.upper_bounds, v_max)

        if initial_positions is not None:
            self.positions = np.asarray(initial_positions, dtype=np.float64).copy()
            if self.positions.shape != (n, self.dimension):
                raise ValueError(f"initial_positions shape {self.positions.shape} != {(n, self.dimension)}")
        else:
            self.positions = self.rng.uniform(self.lower_bounds, self.upper_bounds, size=(n, self.dimension))
        self.velocities = np.zeros_like(self.positions)

        eval_batch = getattr(self.objective_function, "eval_batch", None)
        if eval_batch is not None:
            self.fitness = np.asarray(eval_batch(self.positions), dtype=np.float64)
        else:
            self.fitness = np.array([self.objective_function(p) for p in self.positions], dtype=np.float64)
        best_idx = int(np.argmin(self.fitness))
        self.global_best_score = float(self.fitness[best_idx])
        self.global_best_position = self.positions[best_idx].copy()

    def optimize(self):
        history = []
        n = self.num_particles
        d = self.dimension
        progress_fn = getattr(self.objective_function, "evaluation_progress", None)
        eval_batch = getattr(self.objective_function, "eval_batch", None)
        self_idx = np.arange(n)[:, None]

        for iteration in range(self.max_iterations):
            frac = float(progress_fn()) if progress_fn is not None else (iteration / max(1, self.max_iterations))
            frac = min(max(frac, 0.0), 1.0)
            ts = int(np.clip(round(self.ts_min + (self.ts_max - self.ts_min) * frac), 2, max(2, n - 1)))

            if n >= 3:
                # Sample ts distinct peers != i for all n particles in one vectorized pass
                keys = self.rng.random((n, n - 1))
                if ts < n - 1:
                    nb = np.argpartition(keys, ts - 1, axis=1)[:, :ts]
                else:
                    nb = np.broadcast_to(np.arange(n - 1), (n, n - 1)).copy()
                nb += nb >= self_idx  # shape (n, ts), guaranteed != i

                nb_fit = self.fitness[nb]  # (n, ts)
                dom_mask = nb_fit < self.fitness[:, None]
                dom_count = np.sum(dom_mask, axis=1)
                active = np.flatnonzero(dom_count >= 2)

                if active.size > 0:
                    act_nb = nb[active]
                    act_fit = nb_fit[active]
                    act_mask = dom_mask[active]
                    best_col = np.argmin(np.where(act_mask, act_fit, np.inf), axis=1)
                    worst_col = np.argmax(np.where(act_mask, act_fit, -np.inf), axis=1)
                    rows = np.arange(active.size)
                    idx_best = act_nb[rows, best_col]
                    idx_worst = act_nb[rows, worst_col]
                else:
                    # Plateau guard: pick 2 random peers for all non-best particles
                    best_idx = int(np.argmin(self.fitness))
                    active = np.delete(np.arange(n), best_idx)
                    idx_best = nb[active, 0]
                    idx_worst = nb[active, 1]
                    swap = self.fitness[idx_worst] < self.fitness[idx_best]
                    if np.any(swap):
                        tmp = idx_best[swap].copy()
                        idx_best[swap] = idx_worst[swap]
                        idx_worst[swap] = tmp

                m = active.size
                if m > 0:
                    r1 = self.rng.random((m, d))
                    r2 = self.rng.random((m, d))
                    r3 = self.rng.random((m, d))
                    v_sub = (
                        r1 * self.velocities[active]
                        + r2 * (self.positions[idx_best] - self.positions[active])
                        + self.phi * r3 * (self.positions[idx_worst] - self.positions[active])
                    )
                    v_sub = np.clip(v_sub, -self.v_limit, self.v_limit)
                    p_sub = self.positions[active] + v_sub
                    reflect_bounds(p_sub, v_sub, self.lower_bounds, self.upper_bounds)
                    self.velocities[active] = v_sub
                    self.positions[active] = p_sub

                    if eval_batch is not None:
                        self.fitness[active] = eval_batch(p_sub)
                    else:
                        self.fitness[active] = np.array([self.objective_function(p) for p in p_sub], dtype=np.float64)

                    min_idx = int(np.argmin(self.fitness))
                    if self.fitness[min_idx] < self.global_best_score:
                        self.global_best_score = float(self.fitness[min_idx])
                        self.global_best_position = self.positions[min_idx].copy()

            history.append(self.global_best_score)

        return self.global_best_position, self.global_best_score, history
