"""Unit and integration tests for the classical yield curve PCA module."""

import numpy as np
import pandas as pd
import pytest

from pca_ytm.curve import ORDERED_TENORS, compute_yield_changes, split_by_regimes
from pca_ytm.data import load_yield_curve
from pca_ytm.pca import (
    YieldCurvePCA,
    build_regime_similarity_table,
    build_variance_comparison_table,
    compute_cross_regime_reconstruction_error,
    compute_factor_proxy_correlations,
    compute_loading_similarity,
    compute_reconstruction_metrics,
    fit_pca,
    reconstruct_from_pca,
)


def _synthetic_curve_changes(n_obs: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    tenors = ORDERED_TENORS
    years = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])

    level = np.ones_like(years)
    slope = np.linspace(-1.0, 1.0, len(years))
    curvature = -((years - 7.0) ** 2) + 40.0

    f1 = rng.normal(0.0, 5.0, size=(n_obs, 1))
    f2 = rng.normal(0.0, 2.0, size=(n_obs, 1))
    f3 = rng.normal(0.0, 0.8, size=(n_obs, 1))
    noise = rng.normal(0.0, 0.2, size=(n_obs, len(years)))

    data = f1 * level + f2 * slope + f3 * curvature + noise
    dates = pd.bdate_range("2020-01-01", periods=n_obs)
    return pd.DataFrame(data, index=dates, columns=tenors)


def test_pca_orthonormality_and_full_reconstruction() -> None:
    df = _synthetic_curve_changes()
    res = fit_pca(df, scale=False, name="Synthetic", input_type="changes")

    v = res.loadings.to_numpy()
    np.testing.assert_allclose(v.T @ v, np.eye(len(ORDERED_TENORS)), atol=1e-10)
    assert res.explained_variance_ratio.sum() == pytest.approx(1.0)
    assert res.cumulative_variance_ratio.iloc[-1] == pytest.approx(1.0)

    recon_full = reconstruct_from_pca(res, n_components=len(ORDERED_TENORS))
    np.testing.assert_allclose(recon_full.to_numpy(), df.to_numpy(), atol=1e-10)


def test_canonical_signs_and_correlation_trace() -> None:
    df = _synthetic_curve_changes()
    res_cov = fit_pca(df, scale=False, input_type="changes")

    assert res_cov.loadings["PC1"].mean() >= 0.0
    assert (
        res_cov.loadings.loc[["10Y", "15Y", "20Y", "30Y"], "PC2"].mean()
        >= res_cov.loadings.loc[["3M", "6M", "1Y", "2Y"], "PC2"].mean()
    )
    belly_mean = res_cov.loadings.loc[["2Y", "3Y", "5Y", "7Y"], "PC3"].mean()
    wings_mean = 0.5 * (
        res_cov.loadings.loc[["3M", "6M"], "PC3"].mean()
        + res_cov.loadings.loc[["20Y", "30Y"], "PC3"].mean()
    )
    assert belly_mean >= wings_mean

    res_corr = fit_pca(df, scale=True, input_type="changes")
    assert res_corr.matrix_type == "correlation"
    assert res_corr.eigenvalues.sum() == pytest.approx(len(ORDERED_TENORS), rel=1e-6)


def test_subspace_similarity_identity() -> None:
    df = _synthetic_curve_changes()
    res = fit_pca(df, scale=False, input_type="changes")
    sim = compute_loading_similarity(res, res, n_components=3)
    assert sim["Cos_PC1"] == pytest.approx(1.0)
    assert sim["Cos_PC2"] == pytest.approx(1.0)
    assert sim["Cos_PC3"] == pytest.approx(1.0)
    assert sim["Krzanowski_S"] == pytest.approx(1.0)
    assert sim["Max_Principal_Angle_Deg"] == pytest.approx(0.0, abs=1e-5)


def test_ecb_real_data_pca_regimes_integration() -> None:
    df_wide = load_yield_curve(force_download=False)
    regimes_levels = split_by_regimes(df_wide)
    regimes_changes = {
        label: compute_yield_changes(df_reg, scale_bps=True)
        for label, df_reg in regimes_levels.items()
    }

    pca_chg = YieldCurvePCA(scale=False, input_type="changes")
    results_chg = pca_chg.fit_regimes(regimes_changes)

    pca_lvl = YieldCurvePCA(scale=False, input_type="levels")
    results_lvl = pca_lvl.fit_regimes(regimes_levels)

    var_chg = build_variance_comparison_table(results_chg)
    var_lvl = build_variance_comparison_table(results_lvl)
    assert (var_chg["Cum_PC1_PC3(%)"] > 92.0).all()
    assert (var_lvl["Cum_PC1_PC3(%)"] > 99.0).all()

    full_chg = results_chg["Full Sample (2004-Present)"]
    proxy_corr = compute_factor_proxy_correlations(full_chg, df_wide, n_components=3)
    assert abs(proxy_corr.loc["Mean_Curve", "PC1"]) > 0.90
    assert abs(proxy_corr.loc["Slope_10Y_2Y", "PC2"]) > 0.70
    assert abs(proxy_corr.loc["Butterfly_2Y_5Y_10Y", "PC3"]) > 0.35

    recon_metrics = compute_reconstruction_metrics(
        regimes_changes["Full Sample (2004-Present)"], full_chg, k_values=(1, 2, 3)
    )
    assert recon_metrics.loc["Overall", "R2_3PC"] > 0.92

    sim_table = build_regime_similarity_table(results_chg)
    assert sim_table.loc["Full Sample (2004-Present)", "Krzanowski_S"] == pytest.approx(1.0)

    cross_err = compute_cross_regime_reconstruction_error(regimes_changes, results_chg)
    assert cross_err.loc["Full Sample (2004-Present)", "RMSE_Penalty"] == pytest.approx(0.0, abs=1e-10)
    assert (cross_err["RMSE_Penalty"] >= -1e-10).all()
