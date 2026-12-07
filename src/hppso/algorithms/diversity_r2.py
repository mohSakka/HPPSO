"""Multi-landscape fair behavioral & spatial diversity diagnostics (R2-C11)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist

from experiments.trait_batch import BatchFunction
from hppso.algorithms._pso_bounds import reflect_bounds, velocity_limit
from hppso.utils.seeding import algorithm_rng, shared_initial_population

DIVERSITY_ALGORITHMS = (
    "HPPSO",
    "PSO_Acc4",
    "PSO_Acc2",
    "PSO_m_Orig",
    "PSO_RIW",
)

# Exact attainable states in the legacy 10-state behavioral taxonomy
ATTAINABLE_STATES_LEGACY = {
    "HPPSO": 10,
    "PSO_Acc4": 4,
    "PSO_Acc2": 4,
    "PSO_RIW": 4,
    "PSO_m_Orig": 8,
}


def entropy_and_gini_simpson(counts: np.ndarray, k_att: int) -> dict[str, float]:
    """Compute raw and attainable-state-normalized Shannon entropy & Gini-Simpson."""
    counts = np.asarray(counts, dtype=np.float64)
    total = float(counts.sum())
    if total <= 0:
        return {"H": 0.0, "GS": 0.0, "J_norm": 0.0, "GS_norm": 0.0}
    p = counts / total
    nonzero = p[p > 0]
    h = float(-np.sum(nonzero * np.log(nonzero)))
    gs = float(1.0 - np.sum(p**2))
    j_norm = float(h / np.log(k_att)) if k_att > 1 else 0.0
    gs_max = 1.0 - 1.0 / k_att
    gs_norm = float(gs / gs_max) if gs_max > 0 else 0.0
    return {"H": h, "GS": gs, "J_norm": j_norm, "GS_norm": gs_norm}


def classify_common4_states(
    delta_z: np.ndarray,
    d_inertia: np.ndarray,
    d_cog: np.ndarray,
    d_soc: np.ndarray,
) -> np.ndarray:
    """Classify each particle into K=4 common observable motion states.

    States:
      0: inertia-aligned
      1: personal-best-aligned
      2: global-best-aligned
      3: orthogonal / exploratory residual (induced by coord random draws, peer attraction,
         mutation, or boundary reflections)
    Every PSO-family algorithm shares the exact same K=4 attainable state space.
    """
    n = delta_z.shape[0]
    states = np.full(n, 3, dtype=int)
    eps = 1e-24

    for i in range(n):
        dz = delta_z[i]
        dz_n2 = float(np.dot(dz, dz))
        if dz_n2 <= eps:
            states[i] = 3
            continue

        dirs = (d_inertia[i], d_cog[i], d_soc[i])
        align = np.zeros(3, dtype=np.float64)
        valid_cols = []
        for r, dr in enumerate(dirs):
            dr_n2 = float(np.dot(dr, dr))
            if dr_n2 > eps:
                align[r] = (float(np.dot(dz, dr)) ** 2) / (dz_n2 * dr_n2)
                valid_cols.append(dr)

        if valid_cols:
            B = np.column_stack(valid_cols)  # shape (dim, m<=3)
            q_mat, _ = np.linalg.qr(B, mode="reduced")
            proj = q_mat @ (q_mat.T @ dz)
            resid_n2 = float(np.sum((dz - proj) ** 2))
            ortho_frac = resid_n2 / dz_n2
        else:
            ortho_frac = 1.0

        scores = np.array([align[0], align[1], align[2], ortho_frac], dtype=np.float64)
        states[i] = int(np.argmax(scores))

    return states


def run_diversity_trial(
    problem: dict,
    algo_name: str,
    seed: int,
    pop_size: int,
    budget: int,
    suite_tag: str = "phase1_div",
    n_checkpoints: int = 80,
) -> list[dict]:
    """Run one diversity trajectory trial and return checkpoint metric dicts."""
    if algo_name not in DIVERSITY_ALGORITHMS:
        raise ValueError(f"Unknown diversity algorithm: {algo_name}")

    name = problem["name"]
    batch_fn = BatchFunction(problem)
    lb = np.asarray(problem["bounds"][0], dtype=np.float64)
    ub = np.asarray(problem["bounds"][1], dtype=np.float64)
    width = ub - lb
    dim = lb.size
    v_lim = velocity_limit(lb, ub)

    X0, x0_sha = shared_initial_population(suite_tag, name, seed, pop_size, lb, ub)
    X = X0.copy()
    V = np.zeros((pop_size, dim), dtype=np.float64)

    rng_vel = algorithm_rng(suite_tag, name, seed, algo_name, 0)
    rng_trait = algorithm_rng(suite_tag, name, seed, algo_name, 1)
    rng_inertia = algorithm_rng(suite_tag, name, seed, algo_name, 2)
    rng_peer = algorithm_rng(suite_tag, name, seed, algo_name, 3)
    rng_mut_u = algorithm_rng(suite_tag, name, seed, algo_name, 4)
    rng_mut_z = algorithm_rng(suite_tag, name, seed, algo_name, 5)
    rng_reinit = algorithm_rng(suite_tag, name, seed, algo_name, 6)

    traits = rng_trait.random((pop_size, 4))
    stagnation = np.zeros(pop_size, dtype=int)

    scores = batch_fn(X)
    eval_count = pop_size
    pbests = X.copy()
    pbest_scores = scores.copy()
    gbest = pbests[int(np.argmin(pbest_scores))].copy()
    gbest_score = float(np.min(pbest_scores))

    gens = max(1, budget // pop_size)
    sample_gens = set(
        np.unique(
            np.r_[1, np.geomspace(1, gens, min(40, gens)).astype(int), np.linspace(1, gens, min(40, gens)).astype(int)]
        ).tolist()
    )

    records = []
    gen = 0
    k_att = ATTAINABLE_STATES_LEGACY[algo_name]

    while eval_count < budget:
        gen += 1
        x_prev = X.copy()
        v_prev = V.copy()

        r1 = rng_vel.random((pop_size, dim))
        r2 = rng_vel.random((pop_size, dim))

        if algo_name == "HPPSO":
            c1 = c2 = 2.0
            conf = traits[:, 1][:, None]
            inertia = (0.4 + 0.5 * traits[:, 2])[:, None]
            u_inertia = inertia * V
            u_cog = (1.0 - conf) * c1 * r1 * (pbests - X)
            u_soc = conf * c2 * r2 * (gbest - X)
        elif algo_name == "PSO_Acc2":
            u_inertia = 0.65 * V
            u_cog = 1.0 * r1 * (pbests - X)
            u_soc = 1.0 * r2 * (gbest - X)
        elif algo_name == "PSO_RIW":
            w_t = float(rng_inertia.uniform(0.4, 0.9))
            u_inertia = w_t * V
            u_cog = 2.0 * r1 * (pbests - X)
            u_soc = 2.0 * r2 * (gbest - X)
        else:  # PSO_Acc4 or PSO_m_Orig
            u_inertia = 0.65 * V
            u_cog = 2.0 * r1 * (pbests - X)
            u_soc = 2.0 * r2 * (gbest - X)

        u_peer = np.zeros_like(X)
        if algo_name == "HPPSO" and pop_size > 1:
            opened = traits[:, 3] > 0.5
            open_idx = np.flatnonzero(opened)
            peers = rng_peer.integers(0, pop_size - 1, size=open_idx.size)
            peers += peers >= open_idx
            worse = scores[peers] > scores[open_idx]
            active = open_idx[worse]
            u_peer[active] = 0.4 * (pbests[peers[worse]] - X[active])

        V = np.clip(u_inertia + u_cog + u_soc + u_peer, -v_lim, v_lim)
        X = X + V

        mutated_any = np.zeros(pop_size, dtype=bool)
        if algo_name == "HPPSO":
            mask = rng_mut_u.random((pop_size, dim)) < (0.05 * traits[:, 0])[:, None]
            if np.any(mask):
                X[mask] += (rng_mut_z.standard_normal((pop_size, dim)) * (0.001 * width))[mask]
                mutated_any = mask.any(axis=1)
        elif algo_name == "PSO_m_Orig":
            pmask = rng_mut_u.random(pop_size) < 0.05
            if np.any(pmask):
                X[pmask] += rng_mut_z.standard_normal((int(np.sum(pmask)), dim)) * (0.1 * width)
                mutated_any = pmask

        reflect_bounds(X, V, lb, ub)

        take = min(pop_size, budget - eval_count)
        new_scores = batch_fn(X[:take])
        eval_count += take
        scores[:take] = new_scores
        improved = new_scores < pbest_scores[:take]
        pbest_scores[:take][improved] = new_scores[improved]
        pbests[:take][improved] = X[:take][improved]
        cand_idx = int(np.argmin(pbest_scores))
        if float(pbest_scores[cand_idx]) < gbest_score:
            gbest_score = float(pbest_scores[cand_idx])
            gbest = pbests[cand_idx].copy()

        if algo_name == "HPPSO" and eval_count < budget:
            stagnation = np.where(improved, 0, stagnation + 1)
            reset = stagnation >= 10
            if np.any(reset):
                traits[reset] = rng_reinit.random((int(np.sum(reset)), 4))
                stagnation[reset] = 0

        if gen in sample_gens or eval_count >= budget:
            # Spatial metrics
            z = (X - lb) / width
            centered = z - z.mean(axis=0, keepdims=True)
            dispersion = float(np.sqrt(np.mean(centered**2)))
            pairwise = float(pdist(z).mean() / np.sqrt(dim)) if pop_size > 1 else 0.0
            step_dist = float(np.linalg.norm((X - x_prev) / width, axis=1).mean() / np.sqrt(dim))

            # Legacy 10-state behavioral taxonomy
            mags = np.stack([np.linalg.norm(t / width, axis=1) for t in (u_inertia, u_cog, u_soc, u_peer)], axis=0)
            dom = np.where(mags.max(axis=0) == 0, 4, mags.argmax(axis=0))
            cats10 = 2 * dom + mutated_any.astype(int)
            counts10 = np.bincount(cats10, minlength=10)
            leg = entropy_and_gini_simpson(counts10, k_att)

            # Common 4-state observable displacement-projection taxonomy (K=4 identical for all algos)
            delta_z = (X - x_prev) / width
            d_in = v_prev / width
            d_cg = (pbests - x_prev) / width
            d_sc = (gbest[None, :] - x_prev) / width
            cats4 = classify_common4_states(delta_z, d_in, d_cg, d_sc)
            counts4 = np.bincount(cats4, minlength=4)
            c4 = entropy_and_gini_simpson(counts4, 4)

            records.append(
                {
                    "function": name,
                    "dimension": int(dim),
                    "algorithm": algo_name,
                    "seed": int(seed),
                    "generation": int(gen),
                    "evaluations": int(eval_count),
                    "best_score": float(gbest_score),
                    "x0_sha256": x0_sha,
                    "dispersion": dispersion,
                    "pairwise_dist": pairwise,
                    "step_dist": step_dist,
                    "legacy_H": leg["H"],
                    "legacy_GS": leg["GS"],
                    "legacy_J_norm": leg["J_norm"],
                    "legacy_GS_norm": leg["GS_norm"],
                    "common4_H": c4["H"],
                    "common4_GS": c4["GS"],
                    "common4_J_norm": c4["J_norm"],
                    "common4_GS_norm": c4["GS_norm"],
                    "common4_c0_inertia": int(counts4[0]),
                    "common4_c1_pbest": int(counts4[1]),
                    "common4_c2_gbest": int(counts4[2]),
                    "common4_c3_ortho": int(counts4[3]),
                }
            )

    return records
