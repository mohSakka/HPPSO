"""Random Contrastive Interaction PSO (RCI-PSO; Yang et al., 2023/2024)."""

from __future__ import annotations

import numpy as np

from ._pso_bounds import reflect_bounds, velocity_limit


class RCI_PSO:
    """RCI-PSO following Yang et al. (2023/2024) IEEE TEVC 28(4) [50].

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

        self.fitness = np.array([self.objective_function(p) for p in self.positions], dtype=np.float64)
        best_idx = int(np.argmin(self.fitness))
        self.global_best_score = float(self.fitness[best_idx])
        self.global_best_position = self.positions[best_idx].copy()

    def optimize(self):
        history = []
        n = self.num_particles
        progress_fn = getattr(self.objective_function, "evaluation_progress", None)

        for iteration in range(self.max_iterations):
            frac = float(progress_fn()) if progress_fn is not None else (iteration / max(1, self.max_iterations))
            frac = min(max(frac, 0.0), 1.0)
            ts = int(np.clip(round(self.ts_min + (self.ts_max - self.ts_min) * frac), 2, max(2, n - 1)))

            updated_indices: list[int] = []
            new_positions = self.positions.copy()
            new_velocities = self.velocities.copy()

            if n >= 3:
                for i in range(n):
                    pool = np.delete(np.arange(n), i)
                    sample_sz = min(ts, pool.size)
                    neighbors = self.rng.choice(pool, size=sample_sz, replace=False)
                    # Dominators: peers strictly better than particle i
                    doms = neighbors[self.fitness[neighbors] < self.fitness[i]]
                    if doms.size < 2:
                        continue
                    dom_fits = self.fitness[doms]
                    # Contrastive pair: best dominator (x_d1) and worst dominator (x_d2, max contrast)
                    idx_best = int(doms[int(np.argmin(dom_fits))])
                    idx_worst = int(doms[int(np.argmax(dom_fits))])
                    r1 = self.rng.random(self.dimension)
                    r2 = self.rng.random(self.dimension)
                    r3 = self.rng.random(self.dimension)
                    v_new = (
                        r1 * self.velocities[i]
                        + r2 * (self.positions[idx_best] - self.positions[i])
                        + self.phi * r3 * (self.positions[idx_worst] - self.positions[i])
                    )
                    v_new = np.clip(v_new, -self.v_limit, self.v_limit)
                    new_velocities[i] = v_new
                    new_positions[i] = self.positions[i] + v_new
                    updated_indices.append(i)

            # Plateau guard: if all fitness values are tied (zero strictly better pairs), perturb peers
            if not updated_indices and n >= 3:
                best_idx = int(np.argmin(self.fitness))
                for i in range(n):
                    if i == best_idx:
                        continue
                    pool = np.delete(np.arange(n), i)
                    pair = self.rng.choice(pool, size=2, replace=False)
                    if self.fitness[pair[1]] < self.fitness[pair[0]]:
                        pair = pair[::-1]
                    r1 = self.rng.random(self.dimension)
                    r2 = self.rng.random(self.dimension)
                    r3 = self.rng.random(self.dimension)
                    v_new = (
                        r1 * self.velocities[i]
                        + r2 * (self.positions[pair[0]] - self.positions[i])
                        + self.phi * r3 * (self.positions[pair[1]] - self.positions[i])
                    )
                    v_new = np.clip(v_new, -self.v_limit, self.v_limit)
                    new_velocities[i] = v_new
                    new_positions[i] = self.positions[i] + v_new
                    updated_indices.append(i)

            if updated_indices:
                idx_arr = np.asarray(updated_indices, dtype=int)
                sub_pos = new_positions[idx_arr]
                sub_vel = new_velocities[idx_arr]
                reflect_bounds(sub_pos, sub_vel, self.lower_bounds, self.upper_bounds)
                new_positions[idx_arr] = sub_pos
                new_velocities[idx_arr] = sub_vel
                self.positions = new_positions
                self.velocities = new_velocities
                for i in updated_indices:
                    self.fitness[i] = float(self.objective_function(self.positions[i]))

                min_idx = int(np.argmin(self.fitness))
                if self.fitness[min_idx] < self.global_best_score:
                    self.global_best_score = float(self.fitness[min_idx])
                    self.global_best_position = self.positions[min_idx].copy()

            history.append(self.global_best_score)

        return self.global_best_position, self.global_best_score, history
