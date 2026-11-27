"""Unit tests for NSS pricing, repo-financed telescoping PnL, and PC1/PC2 hedging."""

import numpy as np
import pandas as pd

from pca_ytm.data import load_nss_parameters, load_yield_curve
from pca_ytm.risk import (
    decompose_financed_leg_pnl,
    evaluate_nss_spot_rate_pct,
    solve_pc1_pc2_neutral_wings,
    zcb_price_from_yield_pct,
)


def test_nss_matches_published_ecb_spot_rates() -> None:
    """Verify ECB SV_C_YM NSS parameters match published SR_2Y, SR_5Y, SR_10Y spot rates."""
    df_wide = load_yield_curve(force_download=False)
    df_nss = load_nss_parameters(index=df_wide.index, force_download=False)

    sample_dates = df_wide.index[::250]
    sub_nss = df_nss.loc[sample_dates]
    for tenor, tau in [("2Y", 2.0), ("5Y", 5.0), ("10Y", 10.0)]:
        nss_vals = evaluate_nss_spot_rate_pct(
            tau,
            sub_nss["BETA0"].to_numpy(),
            sub_nss["BETA1"].to_numpy(),
            sub_nss["BETA2"].to_numpy(),
            sub_nss["BETA3"].to_numpy(),
            sub_nss["TAU1"].to_numpy(),
            sub_nss["TAU2"].to_numpy(),
        )
        sr_vals = df_wide.loc[sample_dates, tenor].to_numpy()
        assert np.allclose(nss_vals, sr_vals, atol=1e-6)


def test_telescoping_financed_pnl_identity() -> None:
    """Verify exact telescoping identity between decomposed and direct financed ZCB PnL."""
    notional = 200_000.0
    tau_start = 5.0
    delta_days = 3
    dt = delta_days / 365.25
    y_start = 2.40
    y_aged_t = 2.39
    y_aged_t1 = 2.34
    repo_rate = 3.50

    decomp = decompose_financed_leg_pnl(
        notional=notional,
        tau_start=tau_start,
        delta_days=delta_days,
        yield_start_pct=y_start,
        yield_aged_t_pct=y_aged_t,
        yield_aged_t1_pct=y_aged_t1,
        repo_rate_pct=repo_rate,
    )

    p0 = float(zcb_price_from_yield_pct(y_start, tau_start))
    p1 = float(zcb_price_from_yield_pct(y_aged_t1, tau_start - dt))
    direct_financed_pnl = notional * (p1 - p0) - notional * p0 * (repo_rate / 100.0) * (
        delta_days / 360.0
    )

    assert np.isclose(decomp["total_gross_pnl"], direct_financed_pnl, atol=1e-10)
    assert np.isclose(
        decomp["net_carry_rolldown"] + decomp["curve_shift_pnl"],
        decomp["total_gross_pnl"],
        atol=1e-12,
    )
    assert np.isclose(
        decomp["duration_pnl"] + decomp["convexity_pnl"],
        decomp["curve_shift_pnl"],
        atol=1e-12,
    )


def test_pc1_pc2_neutrality_and_sign_invariance() -> None:
    """Verify 2x2 neutrality, sign-flip invariance, and ZLB conditioning safeguard."""
    loadings = pd.DataFrame(
        {
            "PC1": [0.28, 0.35, 0.36],
            "PC2": [-0.41, -0.20, 0.11],
            "PC3": [0.09, 0.21, 0.07],
        },
        index=["2Y", "5Y", "10Y"],
    )
    sol = solve_pc1_pc2_neutral_wings(loadings, legs=("2Y", "5Y", "10Y"))
    assert sol["well_conditioned"] is True

    d_vec = np.array([sol["d_S"], sol["d_M"], sol["d_L"]], dtype=float)
    assert np.isclose(d_vec @ loadings["PC1"].to_numpy(), 0.0, atol=1e-12)
    assert np.isclose(d_vec @ loadings["PC2"].to_numpy(), 0.0, atol=1e-12)

    # Flipping PC1 and PC2 signs must leave hedge weights unchanged.
    flipped = loadings.copy()
    flipped["PC1"] *= -1.0
    flipped["PC2"] *= -1.0
    sol_flip = solve_pc1_pc2_neutral_wings(flipped, legs=("2Y", "5Y", "10Y"))
    assert np.isclose(sol_flip["d_S"], sol["d_S"], atol=1e-12)
    assert np.isclose(sol_flip["d_L"], sol["d_L"], atol=1e-12)

    # Near-singular ZLB matrix must trigger well_conditioned = False and bounded weights.
    singular = pd.DataFrame(
        {
            "PC1": [0.0001, 0.35, 0.40],
            "PC2": [0.0001, -0.20, 0.10],
        },
        index=["2Y", "5Y", "10Y"],
    )
    sol_bad = solve_pc1_pc2_neutral_wings(singular, legs=("2Y", "5Y", "10Y"))
    assert sol_bad["well_conditioned"] is False
    assert -2.0 <= sol_bad["d_S"] <= 0.0
    assert -2.0 <= sol_bad["d_L"] <= 0.0
