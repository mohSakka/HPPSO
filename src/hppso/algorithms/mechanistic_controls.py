"""Vectorized Phase 1 mechanistic controls (R2-C1, R2-C2, R2-C3, R2-C9)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from experiments.trait_batch import BatchFunction
from hppso.algorithms._pso_bounds import reflect_bounds, velocity_limit
from hppso.utils.seeding import algorithm_rng, shared_initial_population


@dataclass(frozen=True)
class ControlSpec:
    name: str
    c1: float = 2.0
    c2: float = 2.0
    use_conformity: bool = False
    conformity_mode: str = "individual"  # individual | uniform_iter | fixed_half
    w: float = 0.65
    inertia_mode: str = "constant"  # constant | ind_persist | shared_persist | ind_per_iter | shared_per_iter
    use_curiosity: bool = False
    mutation_mode: str = "none"  # none | coord_ind | coord_fixed | coord_shared_iter | particle_fixed
    alpha_mut: float = 0.05
    mut_fixed_p: float = 0.025
    eta: float = 0.001
    use_openness: bool = False
    openness_rule: str = "none"  # none | worse | better | any | random_half | random_matched
    openness_target: str = "pbest"  # pbest | current
    theta: float = 0.5
    lam: float = 0.4
    reinitialize: bool = False
    stagnation_threshold: int = 10
    meta: dict = field(default_factory=dict)


def build_exp01_specs() -> list[ControlSpec]:
    """R2-C1: Effective acceleration controls + decoupled 2^4 factorials (total=2 and total=4)."""
    specs = [
        ControlSpec(name="PSO_Acc4", c1=2.0, c2=2.0),
        ControlSpec(name="PSO_Acc2", c1=1.0, c2=1.0),
        ControlSpec(name="PSO_Conf_Ind_Acc2", c1=2.0, c2=2.0, use_conformity=True, conformity_mode="individual"),
        ControlSpec(name="PSO_Conf_Uniform_Acc2", c1=2.0, c2=2.0, use_conformity=True, conformity_mode="uniform_iter"),
        ControlSpec(
            name="HPPSO_Acc2",
            c1=2.0, c2=2.0, use_conformity=True,
            inertia_mode="ind_persist", use_curiosity=True, mutation_mode="coord_ind",
            use_openness=True, openness_rule="worse", reinitialize=True,
        ),
        ControlSpec(
            name="HPPSO_Acc4",
            c1=4.0, c2=4.0, use_conformity=True,
            inertia_mode="ind_persist", use_curiosity=True, mutation_mode="coord_ind",
            use_openness=True, openness_rule="worse", reinitialize=True,
        ),
    ]
    # Decoupled 2^4 factorials: bit 0=curiosity, 1=conformity, 2=aggressiveness, 3=openness.
    for total_label, c_off, c_on in (("T2", 1.0, 2.0), ("T4", 2.0, 4.0)):
        for mask in range(16):
            curio = bool(mask & 1)
            conf = bool(mask & 2)
            agg = bool(mask & 4)
            opn = bool(mask & 8)
            c = c_on if conf else c_off
            specs.append(
                ControlSpec(
                    name=f"Fact_{total_label}_m{mask:02d}",
                    c1=c,
                    c2=c,
                    use_conformity=conf,
                    inertia_mode="ind_persist" if agg else "constant",
                    use_curiosity=curio,
                    mutation_mode="coord_ind" if curio else "none",
                    use_openness=opn,
                    openness_rule="worse" if opn else "none",
                    reinitialize=True,
                    meta={"factorial_total": total_label, "mask": mask},
                )
            )
    return specs


def build_exp02_specs() -> list[ControlSpec]:
    """R2-C2: Inertia 2x2 (heterogeneity x persistence) + Mutation scale/rate/granularity ladder."""
    specs = []
    for c_label, c_val in (("Acc4", 2.0), ("Acc2", 1.0)):
        for arm_name, mode in (
            ("PSO_w065", "constant"),
            ("PSO_Agg_Ind_Persist", "ind_persist"),
            ("PSO_Agg_Shared_Persist", "shared_persist"),
            ("PSO_Agg_Ind_PerIter", "ind_per_iter"),
            ("PSO_RIW", "shared_per_iter"),
        ):
            specs.append(ControlSpec(name=f"{arm_name}_{c_label}", c1=c_val, c2=c_val, inertia_mode=mode))

    # Mutation ladder (matched w=0.65, c1=c2=2.0)
    specs.extend([
        ControlSpec(name="Mut_None", c1=2.0, c2=2.0, use_curiosity=False, mutation_mode="none"),
        ControlSpec(
            name="Mut_Curio_Ind", c1=2.0, c2=2.0,
            use_curiosity=True, mutation_mode="coord_ind", alpha_mut=0.05, eta=0.001,
        ),
        ControlSpec(
            name="Mut_Coord_Fixed025", c1=2.0, c2=2.0,
            use_curiosity=True, mutation_mode="coord_fixed", mut_fixed_p=0.025, eta=0.001,
        ),
        ControlSpec(
            name="Mut_Coord_SharedIter", c1=2.0, c2=2.0,
            use_curiosity=True, mutation_mode="coord_shared_iter", alpha_mut=0.05, eta=0.001,
        ),
        ControlSpec(
            name="Mut_Particle_MatchedScale", c1=2.0, c2=2.0,
            use_curiosity=True, mutation_mode="particle_fixed", mut_fixed_p=0.025, eta=0.001,
        ),
        ControlSpec(
            name="Mut_PSOm_Orig", c1=2.0, c2=2.0,
            use_curiosity=True, mutation_mode="particle_fixed", mut_fixed_p=0.05, eta=0.1,
        ),
    ])
    return specs


def build_exp03_specs() -> list[ControlSpec]:
    """R2-C3: Openness peer rules & frequency matching in both PSO(1,1) and full HPPSO backbones."""
    rules = (
        ("NoOpen", False, "none", "pbest"),
        ("WorsePbest", True, "worse", "pbest"),
        ("BetterPbest", True, "better", "pbest"),
        ("AnyPbest", True, "any", "pbest"),
        ("RandomHalfPbest", True, "random_half", "pbest"),
        ("RandomMatchedPbest", True, "random_matched", "pbest"),
        ("WorseCurrent", True, "worse", "current"),
    )
    specs = [ControlSpec(name="PSO_Acc4_Ref", c1=2.0, c2=2.0)]
    for label, use_opn, rule, target in rules:
        specs.append(
            ControlSpec(
                name=f"PSOAcc2_{label}",
                c1=1.0, c2=1.0,
                use_openness=use_opn, openness_rule=rule, openness_target=target,
            )
        )
        specs.append(
            ControlSpec(
                name=f"HPPSO_{label}",
                c1=2.0, c2=2.0,
                use_conformity=True,
                inertia_mode="ind_persist",
                use_curiosity=True, mutation_mode="coord_ind",
                use_openness=use_opn, openness_rule=rule, openness_target=target,
                reinitialize=True,
            )
        )
    return specs


def run_control_arm(
    problem: dict,
    spec: ControlSpec,
    seed: int,
    pop_size: int = 50,
    budget: int = 60_000,
    suite_tag: str = "phase1",
    matched_fire_rates: Sequence[float] | None = None,
) -> dict:
    """Execute one control arm with shared X^(0)_{f,s} and orthogonal SeedSequence streams."""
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

    # Independent per-algorithm RNG streams (R2-C9)
    rng_vel = algorithm_rng(suite_tag, name, seed, spec.name, 0)
    rng_trait = algorithm_rng(suite_tag, name, seed, spec.name, 1)
    rng_inertia = algorithm_rng(suite_tag, name, seed, spec.name, 2)
    rng_peer = algorithm_rng(suite_tag, name, seed, spec.name, 3)
    rng_gate = algorithm_rng(suite_tag, name, seed, spec.name, 4)
    rng_mut_u = algorithm_rng(suite_tag, name, seed, spec.name, 5)
    rng_mut_z = algorithm_rng(suite_tag, name, seed, spec.name, 6)
    rng_reinit = algorithm_rng(suite_tag, name, seed, spec.name, 7)

    traits = rng_trait.random((pop_size, 4))
    shared_w = float(0.4 + 0.5 * rng_inertia.random())
    stagnation = np.zeros(pop_size, dtype=int)
    reset_events = 0

    eval_count = 0
    scores = batch_fn(X)
    eval_count += pop_size
    if not np.isfinite(scores).all():
        raise FloatingPointError(f"Non-finite initial scores on {name} {spec.name} seed={seed}")

    pbests = X.copy()
    pbest_scores = scores.copy()
    g_idx = int(np.argmin(pbest_scores))
    gbest = pbests[g_idx].copy()
    gbest_score = float(pbest_scores[g_idx])
    initial_best = gbest_score

    open_attempts = 0
    open_fires = 0
    per_iter_fire_rates: list[float] = []
    it = 0

    while eval_count < budget:
        r1 = rng_vel.random((pop_size, dim))
        r2 = rng_vel.random((pop_size, dim))

        if spec.inertia_mode == "constant":
            inertia = spec.w
        elif spec.inertia_mode == "ind_persist":
            inertia = (0.4 + 0.5 * traits[:, 2])[:, None]
        elif spec.inertia_mode == "shared_persist":
            inertia = shared_w
        elif spec.inertia_mode == "ind_per_iter":
            inertia = rng_inertia.uniform(0.4, 0.9, size=(pop_size, 1))
        elif spec.inertia_mode == "shared_per_iter":
            inertia = float(rng_inertia.uniform(0.4, 0.9))
        else:
            raise ValueError(f"Unknown inertia_mode: {spec.inertia_mode}")

        cognitive = spec.c1 * r1 * (pbests - X)
        social = spec.c2 * r2 * (gbest - X)
        if spec.use_conformity:
            if spec.conformity_mode == "individual":
                conf = traits[:, 1][:, None]
            elif spec.conformity_mode == "uniform_iter":
                conf = float(rng_inertia.random())
            elif spec.conformity_mode == "fixed_half":
                conf = 0.5
            else:
                raise ValueError(f"Unknown conformity_mode: {spec.conformity_mode}")
            cognitive *= (1.0 - conf)
            social *= conf

        V = inertia * V + cognitive + social

        if spec.use_openness and pop_size > 1 and spec.openness_rule != "none":
            opened = traits[:, 3] > spec.theta
            n_open = int(np.sum(opened))
            open_idx = np.flatnonzero(opened)
            peers = rng_peer.integers(0, pop_size - 1, size=n_open)
            peers += peers >= open_idx

            if spec.openness_rule == "worse":
                eligible = scores[peers] > scores[open_idx]
            elif spec.openness_rule == "better":
                eligible = scores[peers] < scores[open_idx]
            elif spec.openness_rule == "any":
                eligible = np.ones(n_open, dtype=bool)
            elif spec.openness_rule == "random_half":
                eligible = rng_gate.random(n_open) < 0.5
            elif spec.openness_rule == "random_matched":
                if matched_fire_rates is None:
                    raise ValueError("random_matched requires matched_fire_rates")
                p_fire = matched_fire_rates[it] if it < len(matched_fire_rates) else matched_fire_rates[-1]
                eligible = rng_gate.random(n_open) < p_fire
            else:
                raise ValueError(f"Unknown openness_rule: {spec.openness_rule}")

            open_attempts += n_open
            n_fire = int(np.sum(eligible))
            open_fires += n_fire
            per_iter_fire_rates.append(float(n_fire / n_open) if n_open > 0 else 0.0)

            active = open_idx[eligible]
            active_peers = peers[eligible]
            if active.size > 0:
                target_pos = pbests[active_peers] if spec.openness_target == "pbest" else X[active_peers]
                V[active] += spec.lam * (target_pos - X[active])
        else:
            per_iter_fire_rates.append(0.0)

        V = np.clip(V, -v_lim, v_lim)
        X = X + V

        if spec.use_curiosity and spec.mutation_mode != "none":
            if spec.mutation_mode == "coord_ind":
                u = rng_mut_u.random((pop_size, dim))
                mask = u < (spec.alpha_mut * traits[:, 0])[:, None]
            elif spec.mutation_mode == "coord_fixed":
                u = rng_mut_u.random((pop_size, dim))
                mask = u < spec.mut_fixed_p
            elif spec.mutation_mode == "coord_shared_iter":
                p_t = spec.alpha_mut * float(rng_mut_u.random())
                u = rng_mut_u.random((pop_size, dim))
                mask = u < p_t
            elif spec.mutation_mode == "particle_fixed":
                pmask = rng_mut_u.random(pop_size) < spec.mut_fixed_p
                mask = np.broadcast_to(pmask[:, None], (pop_size, dim))
            else:
                raise ValueError(f"Unknown mutation_mode: {spec.mutation_mode}")

            if np.any(mask):
                noise = rng_mut_z.standard_normal((pop_size, dim)) * (spec.eta * width)
                X[mask] += noise[mask]

        reflect_bounds(X, V, lb, ub)

        take = min(pop_size, budget - eval_count)
        new_scores = batch_fn(X[:take])
        eval_count += take
        if not np.isfinite(new_scores).all():
            raise FloatingPointError(f"Non-finite objective on {name} {spec.name} seed={seed} eval={eval_count}")

        scores[:take] = new_scores
        improved = new_scores < pbest_scores[:take]
        pbest_scores[:take][improved] = new_scores[improved]
        pbests[:take][improved] = X[:take][improved]

        cand_idx = int(np.argmin(pbest_scores))
        if float(pbest_scores[cand_idx]) < gbest_score:
            gbest_score = float(pbest_scores[cand_idx])
            gbest = pbests[cand_idx].copy()

        if eval_count >= budget:
            break

        if spec.reinitialize:
            stagnation = np.where(improved, 0, stagnation + 1)
            reset = stagnation >= spec.stagnation_threshold
            if np.any(reset):
                traits[reset] = rng_reinit.random((int(np.sum(reset)), 4))
                stagnation[reset] = 0
                reset_events += int(np.sum(reset))

        it += 1

    return {
        "function": name,
        "algorithm": spec.name,
        "seed": int(seed),
        "dimension": int(dim),
        "population": int(pop_size),
        "evaluations": int(eval_count),
        "initial_best": float(initial_best),
        "best_score": float(gbest_score),
        "x0_sha256": x0_sha,
        "reset_events": int(reset_events),
        "open_attempts": int(open_attempts),
        "open_fires": int(open_fires),
        "realized_fire_rate": float(open_fires / open_attempts) if open_attempts > 0 else 0.0,
        "per_iter_fire_rates": per_iter_fire_rates if spec.openness_rule == "worse" and spec.openness_target == "pbest" else None,
    }
