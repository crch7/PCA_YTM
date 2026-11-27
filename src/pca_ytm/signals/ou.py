"""Ornstein-Uhlenbeck AR(1) estimation with Kendall finite-sample bias correction."""

from __future__ import annotations

import numpy as np


def fit_ou_ar1_kendall(
    spread_series_bps: np.ndarray,
    min_half_life: float = 2.0,
    max_half_life: float = 45.0,
) -> dict[str, float | bool]:
    """Fit discretized Ornstein-Uhlenbeck AR(1) process with Kendall bias correction.

    Estimates S_t = c + phi_ols * S_{t-1} + eps_t over N_trans transitions and applies:
        phi_bc = phi_ols + (1 + 3 * phi_ols) / N_trans
        kappa = -ln(phi_bc),   half_life = ln(2) / kappa
    """
    arr = np.asarray(spread_series_bps, dtype=float)
    if arr.ndim != 1 or len(arr) < 10:
        raise ValueError("spread_series_bps must be a 1D array with at least 10 observations.")

    x = arr[:-1]
    y = arr[1:]
    n_trans = len(x)

    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean
    denom = float(np.dot(dx, dx))

    if denom <= 1e-12:
        phi_ols = 1.0
        intercept = 0.0
    else:
        phi_ols = float(np.dot(dx, dy) / denom)
        intercept = float(y_mean - phi_ols * x_mean)

    phi_bc = float(phi_ols + (1.0 + 3.0 * phi_ols) / float(n_trans))
    se_phi = float(np.sqrt(max(1.0 - phi_ols**2, 1e-8) / float(n_trans)))
    t_unit_root = float((phi_ols - 1.0) / se_phi)

    if 0.0 < phi_bc < 1.0:
        kappa = float(-np.log(phi_bc))
        half_life = float(np.log(2.0) / kappa)
        theta_ou = float(intercept / (1.0 - phi_bc))
    else:
        kappa = 0.0
        half_life = float("inf")
        theta_ou = float(np.mean(arr))

    ou_tradable = bool((0.0 < phi_bc < 1.0) and (min_half_life <= half_life <= max_half_life))
    return {
        "phi_ols": phi_ols,
        "phi_bc": phi_bc,
        "kappa": kappa,
        "half_life": half_life,
        "theta_ou": theta_ou,
        "t_unit_root": t_unit_root,
        "ou_tradable": ou_tradable,
    }


def compute_ewma_volatility(diffs: np.ndarray, lam: float = 0.94) -> float:
    """Compute RiskMetrics-style EWMA daily standard deviation of a differenced series."""
    arr = np.asarray(diffs, dtype=float)
    if len(arr) == 0:
        return 0.0
    init_n = min(20, len(arr))
    var = float(np.var(arr[:init_n], ddof=1)) if init_n > 1 else float(arr[0] ** 2)
    one_minus_lam = 1.0 - lam
    for val in arr:
        var = lam * var + one_minus_lam * (float(val) ** 2)
    return float(np.sqrt(max(var, 0.0)))
