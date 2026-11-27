"""Unit tests for Ornstein-Uhlenbeck estimation and robust MAD butterfly signals."""

import numpy as np
import pandas as pd

from pca_ytm.signals import build_butterfly_signals, fit_ou_ar1_kendall


def test_ou_ar1_kendall_recovery_and_random_walk_rejection() -> None:
    """Verify OU half-life recovery on stationary AR(1) and rejection on random walk."""
    rng = np.random.default_rng(123)
    phi_true = 0.85  # half-life ~ 4.265 days
    n = 252
    s = np.zeros(n, dtype=float)
    for t in range(1, n):
        s[t] = phi_true * s[t - 1] + rng.normal(0.0, 1.0)

    res = fit_ou_ar1_kendall(s, min_half_life=2.0, max_half_life=45.0)
    assert res["ou_tradable"] is True
    assert 2.0 <= res["half_life"] <= 10.0
    assert res["phi_bc"] > res["phi_ols"]

    # Deterministic upward trend / unit-root random walk should not be tradable.
    rw = np.linspace(0.0, 100.0, n)
    res_rw = fit_ou_ar1_kendall(rw, min_half_life=2.0, max_half_life=45.0)
    assert res_rw["ou_tradable"] is False


def test_mad_zero_division_protection_on_flat_yields() -> None:
    """Verify flat QE-like windows with MAD == 0 produce finite Z-scores and vol."""
    dates = pd.bdate_range("2020-01-01", periods=260)
    df_wide = pd.DataFrame(
        {
            "2Y": np.full(260, -0.60),
            "5Y": np.full(260, -0.50),
            "10Y": np.full(260, -0.20),
        },
        index=dates,
    )
    w_dates = dates[251:]
    weights_df = pd.DataFrame(
        {
            "d_S": -0.5,
            "d_M": 1.0,
            "d_L": -0.5,
            "well_conditioned": True,
            "is_bad_leverage": False,
        },
        index=w_dates,
    )
    sig_df = build_butterfly_signals(df_wide, weights_df, w_ou=252, w_z=63)
    assert np.all(np.isfinite(sig_df["z_score"]))
    assert np.all(sig_df["scale_z_bps"] >= 0.01)
    assert np.all(sig_df["sigma_sizing_bps"] >= 0.05)


def test_rt_cost_hurdle_filters_small_dislocations() -> None:
    """Verify V2 round-trip cost multiple hurdle blocks sub-threshold spread moves."""
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2020-01-01", periods=260)
    # Small stationary noise (~0.2 bps) around mean -> below 7x round-trip cost (~4.2 bps).
    y5 = 1.00 + 0.002 * rng.normal(size=260)
    df_wide = pd.DataFrame(
        {"2Y": np.full(260, 0.80), "5Y": y5, "10Y": np.full(260, 1.20)},
        index=dates,
    )
    w_dates = dates[251:]
    weights_df = pd.DataFrame(
        {
            "d_S": -0.5,
            "d_M": 1.0,
            "d_L": -0.5,
            "well_conditioned": True,
            "is_bad_leverage": False,
        },
        index=w_dates,
    )
    sig_v2 = build_butterfly_signals(
        df_wide,
        weights_df,
        w_ou=252,
        w_z=126,
        rt_cost_hurdle_multiple=7.0,
        half_spread_bps=0.15,
    )
    assert np.allclose(sig_v2["rt_cost_bps"], 0.60)
    assert np.allclose(sig_v2["hurdle_bps"], 4.20)
    assert not bool(sig_v2["can_enter"].any())
