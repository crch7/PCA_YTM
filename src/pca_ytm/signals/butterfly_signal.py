"""Out-of-sample butterfly spread projection, robust MAD Z-scores, and entry/risk signals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pca_ytm.signals.ou import compute_ewma_volatility, fit_ou_ar1_kendall


def build_butterfly_signals(
    df_wide_pct: pd.DataFrame,
    weights_df: pd.DataFrame,
    legs: tuple[str, str, str] = ("2Y", "5Y", "10Y"),
    w_ou: int = 252,
    w_z: int = 63,
    ewma_lambda: float = 0.94,
    min_half_life: float = 2.0,
    max_half_life: float = 45.0,
    min_scale_bps: float = 0.01,
    mad_fallback_threshold_bps: float = 0.001,
    min_vol_bps: float = 0.05,
    use_bad_leverage_veto: bool = False,
) -> pd.DataFrame:
    """Construct fixed-weight local spread S_tau^(t), OU parameters, MAD Z-score, and risk vol."""
    short_leg, belly_leg, long_leg = legs
    leg_cols = [short_leg, belly_leg, long_leg]
    wide_clean = df_wide_pct[leg_cols].dropna(how="any").sort_index()
    wide_arr_bps = wide_clean.to_numpy(dtype=float) * 100.0
    date_to_pos = {dt: idx for idx, dt in enumerate(wide_clean.index)}

    rows: list[dict[str, object]] = []
    for dt, w_row in weights_df.iterrows():
        pos = date_to_pos.get(dt)
        if pos is None or pos < w_ou - 1:
            continue

        d_s = float(w_row["d_S"])
        d_m = float(w_row["d_M"])
        d_l = float(w_row["d_L"])
        d_vec = np.array([d_s, d_m, d_l], dtype=float)

        # Project yields over [t - w_ou + 1, t] using fixed weights d_t (no axis-rotation jumps).
        s_window = wide_arr_bps[pos - w_ou + 1 : pos + 1] @ d_vec
        ou_res = fit_ou_ar1_kendall(
            s_window,
            min_half_life=min_half_life,
            max_half_life=max_half_life,
        )

        # Robust Z-score over tactical window W_z = 63 with flat-QE zero-MAD safeguard.
        s_z = s_window[-w_z:]
        med_63 = float(np.median(s_z))
        mad_scaled_63 = float(1.4826 * np.median(np.abs(s_z - med_63)))
        std_63_level = float(np.std(s_z, ddof=1))

        if mad_scaled_63 < mad_fallback_threshold_bps:
            scale_z = max(std_63_level, min_scale_bps)
        else:
            scale_z = max(mad_scaled_63, min_scale_bps)

        s_curr = float(s_window[-1])
        z_score = float((s_curr - med_63) / scale_z)

        # Conservative volatility for position sizing: max(EWMA(lambda=0.94), Std_63d).
        ds_diffs = np.diff(s_window)
        sigma_63d = float(np.std(ds_diffs[-w_z:], ddof=1))
        sigma_ewma = compute_ewma_volatility(ds_diffs, lam=ewma_lambda)
        sigma_sizing_bps = max(sigma_ewma, sigma_63d, min_vol_bps)

        well_cond = bool(w_row["well_conditioned"])
        is_bad_lev = bool(w_row["is_bad_leverage"])
        raw_eligible = bool(ou_res["ou_tradable"] and well_cond)
        vetoed = bool(raw_eligible and use_bad_leverage_veto and is_bad_lev)
        can_enter = bool(raw_eligible and not vetoed)

        rows.append(
            {
                "date": dt,
                "d_S": d_s,
                "d_M": d_m,
                "d_L": d_l,
                "S_t_bps": s_curr,
                "med_63_bps": med_63,
                "mad_scaled_63_bps": mad_scaled_63,
                "scale_z_bps": scale_z,
                "z_score": z_score,
                "phi_ols": float(ou_res["phi_ols"]),
                "phi_bc": float(ou_res["phi_bc"]),
                "half_life": float(ou_res["half_life"]),
                "theta_ou_bps": float(ou_res["theta_ou"]),
                "t_unit_root": float(ou_res["t_unit_root"]),
                "ou_tradable": bool(ou_res["ou_tradable"]),
                "sigma_63d_bps": sigma_63d,
                "sigma_ewma_bps": sigma_ewma,
                "sigma_sizing_bps": sigma_sizing_bps,
                "well_conditioned": well_cond,
                "is_bad_leverage": is_bad_lev,
                "raw_eligible": raw_eligible,
                "vetoed_by_bad_leverage": vetoed,
                "can_enter": can_enter,
            }
        )

    out_df = pd.DataFrame(rows).set_index("date").sort_index()
    out_df.index.name = "date"
    return out_df
