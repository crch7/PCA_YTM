"""Unit tests for yield curve construction, regimes, spreads, and summary stats."""

import pandas as pd
import pytest

from pca_ytm.curve import (
    ORDERED_TENORS,
    build_regime_comparison_table,
    compute_curve_spreads,
    compute_summary_statistics,
    compute_yield_changes,
    construct_yield_curve_matrix,
    split_by_regimes,
    split_by_stress_periods,
)


def _sample_wide_df() -> pd.DataFrame:
    dates = pd.to_datetime(["2005-01-03", "2008-10-15", "2015-06-01", "2020-03-16", "2023-05-02"])
    data = {
        "3M": [2.0, 3.0, -0.2, -0.6, 3.1],
        "6M": [2.1, 3.1, -0.2, -0.5, 3.2],
        "1Y": [2.2, 3.2, -0.1, -0.5, 3.1],
        "2Y": [2.4, 3.3, 0.0, -0.6, 2.8],
        "3Y": [2.6, 3.4, 0.1, -0.5, 2.6],
        "5Y": [3.0, 3.6, 0.3, -0.4, 2.4],
        "7Y": [3.3, 3.8, 0.5, -0.2, 2.4],
        "10Y": [3.6, 4.0, 0.8, -0.1, 2.4],
        "15Y": [3.9, 4.2, 1.1, 0.1, 2.5],
        "20Y": [4.1, 4.3, 1.3, 0.2, 2.5],
        "30Y": [4.2, 4.4, 1.4, 0.3, 2.4],
    }
    return pd.DataFrame(data, index=dates)


def test_construct_yield_curve_matrix_orders_columns() -> None:
    rows = []
    for dt in ["2024-01-02", "2024-01-03"]:
        for idx, tenor in enumerate(reversed(ORDERED_TENORS)):
            rows.append({"date": dt, "maturity": tenor, "yield": float(idx)})
    df_clean = pd.DataFrame(rows)
    df_clean["date"] = pd.to_datetime(df_clean["date"])
    wide = construct_yield_curve_matrix(df_clean)
    assert list(wide.columns) == ORDERED_TENORS
    assert wide.shape == (2, len(ORDERED_TENORS))


def test_compute_yield_changes_and_spreads() -> None:
    df = _sample_wide_df()
    changes = compute_yield_changes(df, scale_bps=True)
    assert len(changes) == len(df) - 1
    assert changes.iloc[0]["3M"] == pytest.approx(100.0)

    spreads = compute_curve_spreads(df, scale_bps=True)
    assert spreads.iloc[0]["Slope_10Y_2Y"] == pytest.approx((3.6 - 2.4) * 100.0)
    assert spreads.iloc[0]["Butterfly_2Y_5Y_10Y"] == pytest.approx((2.0 * 3.0 - (2.4 + 3.6)) * 100.0)


def test_regimes_stress_splits_and_summary() -> None:
    df = _sample_wide_df()
    regimes = split_by_regimes(df)
    assert set(regimes.keys()) == {
        "Full Sample (2004-Present)",
        "2004-2011",
        "2012-2021",
        "2021-Present",
    }
    assert len(regimes["2004-2011"]) == 2
    assert len(regimes["2012-2021"]) == 2
    assert len(regimes["2021-Present"]) == 1

    stress = split_by_stress_periods(df)
    assert len(stress["COVID-19 Shock (2020)"]) == 1

    stats = compute_summary_statistics(df)
    assert "AR(1)" in stats.columns
    assert "Kurtosis" in stats.columns

    regimes_chg = {k: compute_yield_changes(v) for k, v in regimes.items()}
    comp = build_regime_comparison_table(regimes, regimes_chg)
    assert "Mean_10Y_(%)" in comp.columns
