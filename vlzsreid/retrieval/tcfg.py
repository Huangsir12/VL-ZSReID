from __future__ import annotations

import math

import numpy as np


def temporal_encoding(
    t: float | np.ndarray,
    dt: int = 16,
    tau_min: float = 2.0,
    tau_max: float = 600.0,
) -> np.ndarray:
    """Sinusoidal time encoding from the paper (Eq. 15-17).

    Returns shape ``(dt,)`` for a scalar and ``(N, dt)`` for an array.
    """
    dt = int(dt)
    if dt % 2 != 0:
        raise ValueError("dt must be even")
    t_arr = np.asarray(t, dtype=np.float64)
    k = np.arange(dt // 2, dtype=np.float64)
    tau = tau_min * (tau_max / tau_min) ** (2.0 * k / dt)
    pe = np.zeros(t_arr.shape + (dt,), dtype=np.float32)
    pe[..., 0::2] = np.sin(t_arr[..., None] / tau)
    pe[..., 1::2] = np.cos(t_arr[..., None] / tau)
    return pe


def time_kernel(
    dt: float,
    min_time: float,
    max_time: float,
    sigma: float,
    slack: float = 5.0,
) -> float:
    """Smooth temporal plausibility.

    ``dt = t_query - t_gallery``. Inside ``[min_time, max_time]`` the kernel is
    1; outside it decays as a Gaussian. ``slack`` allows small negative dt
    (overlapping cameras / clock jitter).
    """
    if dt < min_time - float(slack):
        return 0.0
    if min_time <= dt <= max_time:
        return 1.0
    if sigma <= 0:
        return 0.0
    if dt < min_time:
        excess = float(min_time) - dt
    else:
        excess = dt - float(max_time)
    return float(math.exp(-(excess * excess) / (2.0 * sigma * sigma)))


def spatial_kernel(distance_m: float | None, mu_s: float = 5.0, sigma_s: float = 5.0) -> float:
    if distance_m is None:
        return 1.0
    if sigma_s <= 0:
        return 1.0 if distance_m <= mu_s else 0.0
    excess = max(0.0, float(distance_m) - float(mu_s))
    return float(math.exp(-(excess * excess) / (2.0 * sigma_s * sigma_s)))


def combine_score(
    appearance_sim: float,
    dt: float | None,
    distance_m: float | None,
    *,
    min_time: float,
    max_time: float,
    sigma_time: float,
    mu_s: float,
    sigma_s: float,
    slack: float,
) -> tuple[float, dict[str, float]]:
    kt = 1.0 if dt is None else time_kernel(dt, min_time, max_time, sigma_time, slack)
    ks = spatial_kernel(distance_m, mu_s=mu_s, sigma_s=sigma_s)
    score = float(appearance_sim) * kt * ks
    return score, {
        "appearance": round(float(appearance_sim), 6),
        "temporal": round(float(kt), 6),
        "spatial": round(float(ks), 6),
    }
