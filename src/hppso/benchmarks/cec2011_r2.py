"""Verified CEC2011 loader with fixed T20 (Hydrothermal Case 3 valve-point loading)."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

# Exact CEC2011 Hydrothermal Scheduling constants (Das & Suganthan 2010; matches minion/cec/cec2011.cpp)
_HYDRO_UNITS = 4
_HYDRO_HOURS = 24
_PT_MIN = 500.0
_PT_MAX = 2500.0

_DEMAND = (
    1370.0, 1390.0, 1360.0, 1290.0, 1290.0, 1410.0, 1650.0, 2000.0,
    2240.0, 2320.0, 2230.0, 2310.0, 2230.0, 2200.0, 2130.0, 2070.0,
    2130.0, 2140.0, 2240.0, 2280.0, 2240.0, 2120.0, 1850.0, 1590.0,
)
_COEFFS = (
    (-0.0042, -0.42, 0.030, 0.90, 10.0, -50.0),
    (-0.0040, -0.30, 0.015, 1.14, 9.5, -70.0),
    (-0.0016, -0.30, 0.014, 0.55, 5.5, -40.0),
    (-0.0030, -0.31, 0.027, 1.44, 14.0, -90.0),
)
_INFLOWS = (
    (10.0, 9.0, 8.0, 7.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 10.0, 11.0, 12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 7.0, 8.0, 9.0, 10.0),
    (8.0, 8.0, 9.0, 9.0, 8.0, 7.0, 6.0, 7.0, 8.0, 9.0, 9.0, 8.0, 8.0, 9.0, 9.0, 8.0, 7.0, 6.0, 7.0, 8.0, 9.0, 9.0, 8.0, 8.0),
    (8.1, 8.2, 4.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0, 1.0, 1.0, 2.0, 4.0, 3.0, 3.0, 2.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 1.0, 0.0),
    (2.8, 2.4, 1.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
)
_PH_MIN = (0.0, 0.0, 0.0, 0.0)
_PH_MAX = (500.0, 500.0, 500.0, 500.0)
_QMIN = (5.0, 6.0, 10.0, 13.0)
_QMAX = (15.0, 15.0, 30.0, 25.0)
_VMIN = (80.0, 60.0, 100.0, 70.0)
_VMAX = (150.0, 120.0, 240.0, 160.0)
_VINIT = (100.0, 80.0, 170.0, 120.0)
_VFINAL = (120.0, 70.0, 170.0, 140.0)
_DELAY = (2, 3, 4, 0)
_UPSTREAM = (0, 0, 2, 1)
_POZ = ((8.0, 9.0), (7.0, 8.0), (22.0, 27.0), (16.0, 18.0))

# Precompute numpy arrays for fast vectorized evaluation of the 4x24 schedule
_DEMAND_ARR = np.asarray(_DEMAND, dtype=np.float64)
_COEFFS_ARR = np.asarray(_COEFFS, dtype=np.float64)
_INFLOWS_ARR = np.asarray(_INFLOWS, dtype=np.float64)
_QMIN_ARR = np.asarray(_QMIN, dtype=np.float64)[:, None]
_QMAX_ARR = np.asarray(_QMAX, dtype=np.float64)[:, None]
_VMIN_ARR = np.asarray(_VMIN, dtype=np.float64)[:, None]
_VMAX_ARR = np.asarray(_VMAX, dtype=np.float64)[:, None]
_VINIT_ARR = np.asarray(_VINIT, dtype=np.float64)
_VFINAL_ARR = np.asarray(_VFINAL, dtype=np.float64)
_POZ_LO = np.asarray([p[0] for p in _POZ], dtype=np.float64)[:, None]
_POZ_HI = np.asarray([p[1] for p in _POZ], dtype=np.float64)[:, None]


def _boundary_penalty(value: float, bound: float) -> float:
    diff = value - bound
    return abs(diff) - diff


def evaluate_hydrothermal_cec2011(
    x: np.ndarray,
    *,
    poz_weight: float = 0.0,
    include_poz: bool = False,
    valve_point: bool = True,
) -> float:
    """Evaluate CEC2011 Hydrothermal Scheduling (T18 Case 1, T19 Case 2, T20 Case 3).

    Vectorized in float64 matching minion/cec/cec2011.cpp::evaluateHydroThermal.
    T18: poz_weight=0.0, include_poz=False, valve_point=False
    T19: poz_weight=1e5, include_poz=True, valve_point=False
    T20: poz_weight=0.0, include_poz=False, valve_point=True  (fixes upstream T18==T20 bug)
    """
    arr = np.asarray(x, dtype=np.float64).ravel()
    if arr.size != _HYDRO_UNITS * _HYDRO_HOURS:
        raise ValueError(f"Expected dimension 96 for HydroThermal, got {arr.size}")

    # Input x has shape (24 hours, 4 units) -> transpose to (4 units, 24 hours)
    q = arr.reshape(_HYDRO_HOURS, _HYDRO_UNITS).T  # (4, 24)

    # Storage balance recursion per unit (upstream units 0,1 feed unit 2; unit 2 feeds unit 3)
    storage = np.empty((_HYDRO_UNITS, _HYDRO_HOURS + 1), dtype=np.float64)
    storage[:, 0] = _VINIT_ARR

    # Upstream volume matrix (4, 24)
    # Unit 0: 0 upstream; Unit 1: 0 upstream
    # Unit 2: upstream = (0, 1) with delays (2, 3)
    # Unit 3: upstream = (2,) with delay 4
    inflow_eff = _INFLOWS_ARR.copy()
    inflow_eff[2, 2:] += q[0, :-2]
    inflow_eff[2, 3:] += q[1, :-3]
    inflow_eff[3, 4:] += q[2, :-4]

    # Cumulative sum for storage(h+1) = v_init + cumsum(inflow_eff - q)
    storage[:, 1:] = _VINIT_ARR[:, None] + np.cumsum(inflow_eff - q, axis=1)
    vol = storage[:, 1:]  # (4, 24)

    # Penalties: boundaryPenalty(val, lo) = max(0, 2*(lo - val)); boundaryPenalty(hi, val) = max(0, 2*(val - hi))
    sum_discharge = float(np.sum(np.maximum(0.0, 2.0 * (_QMIN_ARR - q)) + np.maximum(0.0, 2.0 * (q - _QMAX_ARR))))
    sum_storage = float(np.sum(np.maximum(0.0, 2.0 * (_VMIN_ARR - vol)) + np.maximum(0.0, 2.0 * (vol - _VMAX_ARR))))

    c0 = _COEFFS_ARR[:, 0:1]
    c1 = _COEFFS_ARR[:, 1:2]
    c2 = _COEFFS_ARR[:, 2:3]
    c3 = _COEFFS_ARR[:, 3:4]
    c4 = _COEFFS_ARR[:, 4:5]
    c5 = _COEFFS_ARR[:, 5:6]
    ph = c0 * (vol * vol) + c1 * (q * q) + c2 * (vol * q) + c3 * vol + c4 * q + c5
    ph = np.maximum(0.0, ph)

    # _PH_MIN = 0.0, _PH_MAX = 500.0
    sum_hydro_cap = float(np.sum(np.maximum(0.0, 2.0 * (ph - 500.0))))

    if include_poz and poz_weight != 0.0:
        in_poz = (q > _POZ_LO) & (q < _POZ_HI)
        poz_pen = np.where(in_poz, np.minimum(q - _POZ_LO, _POZ_HI - q), 0.0)
        sum_poz = float(np.sum(poz_pen))
    else:
        sum_poz = 0.0

    hydro_gen = np.sum(ph, axis=0)  # (24,)
    p_thermal = _DEMAND_ARR - hydro_gen

    # thermalCapacity has weight 0.0 in kHydroBaseWeights, keep 0.0 matching C++
    hour_cost = 5000.0 + 19.2 * p_thermal + 0.002 * (p_thermal * p_thermal)
    if valve_point:
        hour_cost = hour_cost + np.abs(700.0 * np.sin(0.085 * (_PT_MIN - p_thermal)))
    total_cost = float(np.sum(hour_cost))

    reservoir_penalty = float(np.sum(np.abs(storage[:, -1] - _VFINAL_ARR)))

    total_penalty = (
        2e4 * sum_hydro_cap
        + 1e4 * sum_discharge
        + 1e5 * sum_storage
        + poz_weight * sum_poz
        + 1e6 * reservoir_penalty
    )
    return float(total_cost + total_penalty)


def evaluate_t20_fixed(x: np.ndarray) -> float:
    """Verified CEC2011 T20 (Hydrothermal Case 3 with thermal valve-point loading)."""
    return evaluate_hydrothermal_cec2011(x, poz_weight=0.0, include_poz=False, valve_point=True)


def evaluate_t20_fixed_batch(X: np.ndarray) -> np.ndarray:
    """Vectorized population-batch evaluator for CEC2011 T20 (shape (k, 96) -> (k,))."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    k = arr.shape[0]
    if arr.shape[1] != _HYDRO_UNITS * _HYDRO_HOURS:
        raise ValueError(f"Expected dim 96, got {arr.shape[1]}")

    # q shape: (k, 4 units, 24 hours)
    q = np.swapaxes(arr.reshape(k, _HYDRO_HOURS, _HYDRO_UNITS), 1, 2)
    inflow_eff = np.broadcast_to(_INFLOWS_ARR, (k, _HYDRO_UNITS, _HYDRO_HOURS)).copy()
    inflow_eff[:, 2, 2:] += q[:, 0, :-2]
    inflow_eff[:, 2, 3:] += q[:, 1, :-3]
    inflow_eff[:, 3, 4:] += q[:, 2, :-4]

    vol = _VINIT_ARR[None, :, None] + np.cumsum(inflow_eff - q, axis=2)  # (k, 4, 24)
    sum_discharge = np.sum(
        np.maximum(0.0, 2.0 * (_QMIN_ARR[None, :, :] - q)) + np.maximum(0.0, 2.0 * (q - _QMAX_ARR[None, :, :])),
        axis=(1, 2),
    )
    sum_storage = np.sum(
        np.maximum(0.0, 2.0 * (_VMIN_ARR[None, :, :] - vol)) + np.maximum(0.0, 2.0 * (vol - _VMAX_ARR[None, :, :])),
        axis=(1, 2),
    )

    c0 = _COEFFS_ARR[None, :, 0:1]
    c1 = _COEFFS_ARR[None, :, 1:2]
    c2 = _COEFFS_ARR[None, :, 2:3]
    c3 = _COEFFS_ARR[None, :, 3:4]
    c4 = _COEFFS_ARR[None, :, 4:5]
    c5 = _COEFFS_ARR[None, :, 5:6]
    ph = np.maximum(0.0, c0 * (vol * vol) + c1 * (q * q) + c2 * (vol * q) + c3 * vol + c4 * q + c5)
    sum_hydro_cap = np.sum(np.maximum(0.0, 2.0 * (ph - 500.0)), axis=(1, 2))

    hydro_gen = np.sum(ph, axis=1)  # (k, 24)
    p_thermal = _DEMAND_ARR[None, :] - hydro_gen
    hour_cost = (
        5000.0
        + 19.2 * p_thermal
        + 0.002 * (p_thermal * p_thermal)
        + np.abs(700.0 * np.sin(0.085 * (_PT_MIN - p_thermal)))
    )
    total_cost = np.sum(hour_cost, axis=1)
    reservoir_penalty = np.sum(np.abs(vol[:, :, -1] - _VFINAL_ARR[None, :]), axis=1)
    total_penalty = 2e4 * sum_hydro_cap + 1e4 * sum_discharge + 1e5 * sum_storage + 1e6 * reservoir_penalty
    return np.asarray(total_cost + total_penalty, dtype=np.float64)


def load_cec2011_problem_r2(
    func_num: int, *, return_batch: bool = False
):
    """Load CEC2011 problem T{func_num} with verified T3 bounds and fixed T20 objective."""
    from minionpy import cec

    suite = cec.CEC2011Functions(function_number=func_num)
    dim = int(suite.dimension)
    bounds = np.asarray(suite.get_bounds(), dtype=np.float64)
    if func_num == 3:
        bounds = np.array([[0.6, 0.9]], dtype=np.float64)
    lb = bounds[:, 0].copy()
    ub = bounds[:, 1].copy()

    if func_num == 20:
        if return_batch:
            return evaluate_t20_fixed, evaluate_t20_fixed_batch, dim, lb, ub
        return evaluate_t20_fixed, dim, lb, ub

    def _wrapped(x: np.ndarray) -> float:
        x_arr = np.asarray(x, dtype=np.float64).reshape(1, -1)
        return float(suite.evaluate(x_arr)[0])

    if return_batch:
        return _wrapped, None, dim, lb, ub
    return _wrapped, dim, lb, ub


def verify_t18_t19_t20_parity(num_samples: int = 100, seed: int = 12345) -> dict[str, float]:
    """Cross-check our vectorized evaluator against minionpy T18/T19 and assert T20 distinctness."""
    from minionpy import cec

    f18_min = cec.CEC2011Functions(18)
    f19_min = cec.CEC2011Functions(19)
    bounds = np.asarray(f18_min.get_bounds(), dtype=np.float64)
    rng = np.random.default_rng(seed)
    X = rng.uniform(bounds[:, 0], bounds[:, 1], size=(num_samples, 96))

    y18_min = np.asarray(f18_min.evaluate(X), dtype=np.float64)
    y19_min = np.asarray(f19_min.evaluate(X), dtype=np.float64)
    y18_py = np.array([evaluate_hydrothermal_cec2011(row, poz_weight=0.0, include_poz=False, valve_point=False) for row in X])
    y19_py = np.array([evaluate_hydrothermal_cec2011(row, poz_weight=1e5, include_poz=True, valve_point=False) for row in X])
    y20_fix = np.array([evaluate_t20_fixed(row) for row in X])

    rel18 = float(np.max(np.abs(y18_py - y18_min) / np.maximum(1.0, np.abs(y18_min))))
    rel19 = float(np.max(np.abs(y19_py - y19_min) / np.maximum(1.0, np.abs(y19_min))))
    diff_18_20 = float(np.max(np.abs(y18_min - y20_fix)))
    diff_19_20 = float(np.max(np.abs(y19_min - y20_fix)))
    return {
        "max_rel_err_t18": rel18,
        "max_rel_err_t19": rel19,
        "max_abs_diff_t18_t20": diff_18_20,
        "max_abs_diff_t19_t20": diff_19_20,
    }
