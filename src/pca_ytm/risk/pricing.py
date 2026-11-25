"""Zero-coupon bond pricing, Nelson-Siegel-Svensson curve evaluation, and financed PnL attribution."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from pca_ytm.curve.construction import TENOR_TO_YEARS


def evaluate_nss_spot_rate_pct(
    tau: float | np.ndarray,
    beta0: float | np.ndarray,
    beta1: float | np.ndarray,
    beta2: float | np.ndarray,
    beta3: float | np.ndarray,
    tau1: float | np.ndarray,
    tau2: float | np.ndarray,
) -> float | np.ndarray:
    """Evaluate the ECB Nelson-Siegel-Svensson continuously compounded spot rate (in percent)."""
    tau_arr = np.asarray(tau, dtype=float)
    x1 = np.where(tau_arr > 1e-8, tau_arr / np.maximum(tau1, 1e-8), 1e-8)
    x2 = np.where(tau_arr > 1e-8, tau_arr / np.maximum(tau2, 1e-8), 1e-8)

    exp1 = np.exp(-x1)
    exp2 = np.exp(-x2)
    f1 = np.where(tau_arr > 1e-8, (1.0 - exp1) / x1, 1.0)
    f2 = f1 - exp1
    f3 = np.where(tau_arr > 1e-8, (1.0 - exp2) / x2 - exp2, 0.0)

    res = beta0 + beta1 * f1 + beta2 * f2 + beta3 * f3
    if np.ndim(tau) == 0 and np.ndim(beta0) == 0:
        return float(res)
    return res


def evaluate_curve_at_maturity_pct(
    tau: float,
    nss_row: np.ndarray | None = None,
    yield_row_pct: np.ndarray | None = None,
    tenor_years: np.ndarray | None = None,
) -> float:
    """Evaluate spot yield (in percent) at arbitrary maturity tau via NSS or log-discount spline."""
    if tau <= 0.0:
        raise ValueError(f"Maturity tau must be positive, got {tau}.")

    if nss_row is not None and not np.any(np.isnan(nss_row)):
        b0, b1, b2, b3, t1, t2 = nss_row
        return float(evaluate_nss_spot_rate_pct(tau, b0, b1, b2, b3, t1, t2))

    if yield_row_pct is None or tenor_years is None:
        raise ValueError("Fallback spline interpolation requires yield_row_pct and tenor_years.")

    # Interpolate log-discount factors ln D(t) = -(y_pct / 100) * t smoothly.
    t_grid = np.concatenate(([0.0], tenor_years))
    log_disc = np.concatenate(([0.0], -(yield_row_pct / 100.0) * tenor_years))
    spline = CubicSpline(t_grid, log_disc, bc_type="natural")
    log_d_tau = float(spline(tau))
    return float((-log_d_tau / tau) * 100.0)


def zcb_price_from_yield_pct(
    yield_pct: float | np.ndarray,
    tau: float | np.ndarray,
) -> float | np.ndarray:
    """Compute zero-coupon bond price P(tau) = exp(-(y_pct / 100) * tau) under continuous compounding."""
    z_dec = np.asarray(yield_pct, dtype=float) / 100.0
    t_arr = np.asarray(tau, dtype=float)
    price = np.exp(-z_dec * t_arr)
    if np.ndim(yield_pct) == 0 and np.ndim(tau) == 0:
        return float(price)
    return price


def zcb_dv01_from_yield_pct(
    yield_pct: float | np.ndarray,
    tau: float | np.ndarray,
) -> float | np.ndarray:
    """Compute DV01 per 1 EUR notional: tau * P(tau) * 1e-4 (EUR per 1 bp yield move)."""
    price = zcb_price_from_yield_pct(yield_pct, tau)
    dv01 = np.asarray(tau, dtype=float) * price * 1e-4
    if np.ndim(yield_pct) == 0 and np.ndim(tau) == 0:
        return float(dv01)
    return dv01


def notional_from_dv01_budget(
    dv01_eur_per_bp: float,
    yield_pct: float,
    tau: float,
) -> float:
    """Convert a target DV01 budget (EUR/bp) into exact ZCB notional (EUR)."""
    unit_dv01 = float(zcb_dv01_from_yield_pct(yield_pct, tau))
    if unit_dv01 <= 0.0:
        raise ValueError("Unit DV01 must be positive.")
    return float(dv01_eur_per_bp / unit_dv01)


def decompose_financed_leg_pnl(
    notional: float,
    tau_start: float,
    delta_days: int,
    yield_start_pct: float,
    yield_aged_t_pct: float,
    yield_aged_t1_pct: float,
    repo_rate_pct: float,
) -> dict[str, float]:
    """Telescoping financed PnL decomposition for an aging zero-coupon bond leg.

    Between t and t+1 (delta_days calendar days, dt = delta_days / 365.25),
    total financed gross PnL splits without residual into:
      - net_carry_rolldown = N * [P_t(tau - dt) - P_t(tau)] - N * P_t(tau) * r_repo * (days / 360)
      - curve_shift_pnl = N * [P_{t+1}(tau - dt) - P_t(tau - dt)]
    where curve_shift_pnl further splits into first-order duration and convexity.
    """
    dt_years = float(delta_days) / 365.25
    tau_aged = max(tau_start - dt_years, 1e-6)

    p_t_start = float(zcb_price_from_yield_pct(yield_start_pct, tau_start))
    p_t_aged = float(zcb_price_from_yield_pct(yield_aged_t_pct, tau_aged))
    p_t1_aged = float(zcb_price_from_yield_pct(yield_aged_t1_pct, tau_aged))

    unfinanced_carry_rolldown = notional * (p_t_aged - p_t_start)
    repo_financing_cost = notional * p_t_start * (repo_rate_pct / 100.0) * (float(delta_days) / 360.0)
    net_carry_rolldown = unfinanced_carry_rolldown - repo_financing_cost

    curve_shift_pnl = notional * (p_t1_aged - p_t_aged)
    dy_dec = (yield_aged_t1_pct - yield_aged_t_pct) / 100.0
    duration_pnl = -notional * tau_aged * p_t_aged * dy_dec
    convexity_pnl = curve_shift_pnl - duration_pnl

    total_gross_pnl = net_carry_rolldown + curve_shift_pnl
    return {
        "unfinanced_carry_rolldown": float(unfinanced_carry_rolldown),
        "repo_financing_cost": float(repo_financing_cost),
        "net_carry_rolldown": float(net_carry_rolldown),
        "curve_shift_pnl": float(curve_shift_pnl),
        "duration_pnl": float(duration_pnl),
        "convexity_pnl": float(convexity_pnl),
        "total_gross_pnl": float(total_gross_pnl),
    }


def get_tenor_years_array(tenors: list[str]) -> np.ndarray:
    """Map ordered maturity labels to numeric years."""
    return np.array([TENOR_TO_YEARS[t] for t in tenors], dtype=float)
