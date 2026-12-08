"""Shared velocity limits and reflecting boundaries for PSO variants."""

import numpy as np


def velocity_limit(lower, upper, v_max=None):
    """Default to 20% of the range; explicit limits are absolute magnitudes."""
    limit = 0.2 * (upper - lower) if v_max is None else v_max
    limit = np.broadcast_to(np.asarray(limit, dtype=float), lower.shape).copy()
    if np.any(limit < 0) or np.any(np.isnan(limit)):
        raise ValueError("v_max must be nonnegative")
    return limit


def reflect_bounds(positions, velocities, lower, upper):
    """Fold arbitrary overshoots into bounds, reversing velocity at each bounce.

    Handles multiple crossings without loops. Fixed dimensions are pinned with
    zero velocity. Both input arrays are updated in place.
    """
    outside = (positions < lower) | (positions > upper)
    if np.any(outside):
        rows, cols = np.nonzero(outside)
        lo_c = lower[cols]
        w_c = upper[cols] - lo_c
        fixed_c = w_c == 0.0
        safe_w = np.where(fixed_c, 1.0, w_c)
        two_w = 2.0 * safe_w
        phase = np.remainder(positions[rows, cols] - lo_c, two_w)
        positions[rows, cols] = lo_c + np.minimum(phase, two_w - phase)
        rev = phase >= safe_w
        if np.any(rev):
            velocities[rows[rev], cols[rev]] *= -1.0
    fixed = lower == upper
    if np.any(fixed):
        positions[:, fixed] = lower[fixed]
        velocities[:, fixed] = 0.0
