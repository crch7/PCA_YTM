"""Unit tests for no-look-ahead execution delay, rebalancing bands, and cost sensitivity."""

import numpy as np
import pandas as pd

from pca_ytm.backtest import (
    compute_performance_metrics,
    run_butterfly_backtest,
    run_cost_sensitivity_analysis,
)


def _synthetic_backtest_inputs(n_days: int = 12):
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    # Create a clean yield shock on day 2 after signal on day 1.
    y2 = np.full(n_days, 2.50)
    y5 = np.full(n_days, 2.50)
    y10 = np.full(n_days, 2.50)
    y5[3:] = 2.30  # belly rallies on day 3 -> profitable for Long Butterfly opened at day 2 close

    df_wide = pd.DataFrame({"2Y": y2, "5Y": y5, "10Y": y10}, index=dates)
    repo = pd.Series(np.full(n_days, 3.0), index=dates)

    z_scores = np.zeros(n_days)
    z_scores[1] = 2.5   # triggers entry order at day 1 close -> executes at day 2 close
    z_scores[4] = 0.0   # triggers exit order at day 4 close -> executes at day 5 close

    signals_df = pd.DataFrame(
        {
            "d_S": -0.5,
            "d_M": 1.0,
            "d_L": -0.5,
            "z_score": z_scores,
            "half_life": 10.0,
            "sigma_sizing_bps": 2.0,
            "well_conditioned": True,
            "can_enter": True,
        },
        index=dates,
    )
    return dates, df_wide, repo, signals_df


def test_execution_delay_no_lookahead_and_cost_linearity() -> None:
    """Verify signal at day 1 executes at day 2 close, earns PnL from day 3, and linear costs."""
    dates, df_wide, repo, signals_df = _synthetic_backtest_inputs()

    bt = run_butterfly_backtest(
        model_name="Test",
        df_wide_pct=df_wide,
        signals_df=signals_df,
        overnight_rate_pct=repo,
        nss_params_df=None,
        half_spread_bps=0.15,
    )

    daily = bt.daily_df
    # Day 1 (signal day) must still be flat and have zero PnL/cost.
    assert daily.loc[dates[1], "position_eod"] == 0
    assert daily.loc[dates[1], "gross_pnl"] == 0.0

    # Day 2 executes open at close -> position_eod == 1, but PnL over (day 1, day 2] is still 0.
    assert daily.loc[dates[2], "trade_action"] == "open"
    assert daily.loc[dates[2], "position_eod"] == 1
    assert daily.loc[dates[2], "gross_pnl"] == 0.0
    assert daily.loc[dates[2], "transaction_cost"] > 0.0

    # Day 3 earns positive PnL from 5Y yield drop.
    assert daily.loc[dates[3], "position_held"] == 1
    assert daily.loc[dates[3], "gross_pnl"] > 0.0

    # Verify cost sensitivity and breakeven calculation.
    sens_df, breakeven = run_cost_sensitivity_analysis({"Test": bt}, cost_grid_bps=[0.0, 0.15, 0.50])
    assert breakeven["Test"] > 0.0
    m0 = compute_performance_metrics(bt, half_spread_override=0.0)
    m_base = compute_performance_metrics(bt)
    assert np.isclose(m0["Transaction_Costs_(EUR)"], 0.0)
    assert m0["Total_Net_PnL_(EUR)"] > m_base["Total_Net_PnL_(EUR)"]


def test_no_rebalance_band_suppresses_small_weight_drift() -> None:
    """Verify wing notionals stay untouched when target weight drift is within 0.05."""
    dates, df_wide, repo, signals_df = _synthetic_backtest_inputs(n_days=10)
    # Keep position open through day 6; shift d_S slightly by 0.02 (< 0.05 band).
    signals_df["z_score"] = [0.0, 2.5, 1.5, 1.5, 1.5, 1.5, 0.0, 0.0, 0.0, 0.0]
    signals_df.iloc[2:6, signals_df.columns.get_loc("d_S")] = -0.52

    bt = run_butterfly_backtest(
        model_name="BandTest",
        df_wide_pct=df_wide,
        signals_df=signals_df,
        overnight_rate_pct=repo,
        nss_params_df=None,
        no_rebalance_band=0.05,
    )
    assert int(bt.daily_df["rebalanced"].sum()) == 0
