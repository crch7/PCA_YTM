"""Unit tests for no-look-ahead execution delay, rebalancing bands, and cost sensitivity."""

import numpy as np
import pandas as pd

from pca_ytm.backtest import (
    build_train_test_comparison_table,
    build_wfo_comparison_table,
    compute_performance_metrics,
    run_butterfly_backtest,
    run_cost_sensitivity_analysis,
    run_rolling_walk_forward,
    summarize_exit_reasons,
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


def test_locked_exit_weights_prevents_phantom_stop_from_weight_rotation() -> None:
    """Verify V2 lock_exit_weights ignores rotating signal z_score spikes when yields are flat."""
    dates = pd.bdate_range("2024-01-01", periods=15)
    # Yields stay constant after entry except final profit revert on day 10.
    y2 = np.full(15, 2.00)
    y5 = np.full(15, 2.20)
    y10 = np.full(15, 2.00)
    y5[10:] = 2.00
    df_wide = pd.DataFrame({"2Y": y2, "5Y": y5, "10Y": y10}, index=dates)
    repo = pd.Series(np.full(15, 2.0), index=dates)

    # Inject a fake z_score spike (4.5 >= stop_z) on day 4 as if rolling weights rotated,
    # even though underlying 2Y/5Y/10Y yields did not move against the held butterfly!
    z_scores = np.full(15, 1.5)
    z_scores[1] = 2.5
    z_scores[4] = 4.5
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

    bt_v1 = run_butterfly_backtest(
        "V1_PhantomStop",
        df_wide,
        signals_df,
        repo,
        stop_z=3.5,
        no_rebalance_band=999.0,
        lock_exit_weights=False,
    )
    bt_v2 = run_butterfly_backtest(
        "V2_LockedExit",
        df_wide,
        signals_df,
        repo,
        stop_z=3.5,
        no_rebalance_band=999.0,
        lock_exit_weights=True,
        exit_z_window=10,
    )

    assert bt_v1.trades_df.iloc[0]["exit_reason"] == "stop_loss"
    assert bt_v2.trades_df.iloc[0]["exit_reason"] == "take_profit"

    exit_summary = summarize_exit_reasons(bt_v2)
    assert "take_profit" in exit_summary.index

    split_tbl = build_train_test_comparison_table(
        {"V2": bt_v2}, train_end="2024-01-10", test_start="2024-01-11"
    )
    assert len(split_tbl) == 3


def test_rolling_walk_forward_causality_and_defensive_mode() -> None:
    """Verify annual rolling WFO runs across 6Y synthetic history without NaNs or look-ahead."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2017-01-02", periods=1820)
    n = len(dates)
    y2 = 1.0 + np.cumsum(rng.normal(0.0, 0.01, n))
    y10 = 1.8 + np.cumsum(rng.normal(0.0, 0.01, n))
    # Mean-reverting belly dislocation around midpoint of wings
    fly_noise = np.zeros(n)
    for i in range(1, n):
        fly_noise[i] = 0.85 * fly_noise[i - 1] + rng.normal(0.0, 0.03)
    y5 = 0.5 * (y2 + y10) + fly_noise
    df_wide = pd.DataFrame({"2Y": y2, "5Y": y5, "10Y": y10}, index=dates)
    repo = pd.Series(np.full(n, 1.5), index=dates)

    w_dates = dates[252:]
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

    wfo = run_rolling_walk_forward(
        model_name="Synthetic WFO",
        df_wide_pct=df_wide,
        weights_df=weights_df,
        overnight_rate_pct=repo,
        nss_params_df=None,
        train_years=4,
        entry_z_grid=(1.75, 2.0),
        hurdle_grid=(3.0, 5.0),
        min_train_trades=1,
        allow_defensive=True,
    )

    assert set(wfo.fold_schedule_df.index) == {2022, 2023}
    assert np.all(np.isfinite(wfo.oos_backtest.daily_df["equity_eur"]))
    tbl = build_wfo_comparison_table({"Synthetic WFO": wfo})
    assert "WFE_Ratio" in tbl.columns
    assert "Breakeven_c*_(bps)" in tbl.columns


def test_rolling_walk_forward_realtime_regime_guard_unlocks_cycle_transition() -> None:
    """Verify realtime_regime_guard stays active across regime transitions under prudent floors."""
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2017-01-02", periods=1820)
    n = len(dates)

    # First 5 years (~1300 bdays): ultra-low flat volatility so no profitable training trades occur.
    fly_noise = np.zeros(n)
    y2 = np.full(n, 0.20)
    y10 = np.full(n, 1.00)
    for i in range(1, n):
        if dates[i].year >= 2022:
            y2[i] = y2[i - 1] + rng.normal(0.0, 0.04)
            y10[i] = y10[i - 1] + rng.normal(0.0, 0.04)
            fly_noise[i] = 0.78 * fly_noise[i - 1] + rng.normal(0.0, 0.045)
        else:
            y2[i] = y2[i - 1] + rng.normal(0.0, 0.001)
            y10[i] = y10[i - 1] + rng.normal(0.0, 0.001)
            fly_noise[i] = 0.85 * fly_noise[i - 1] + rng.normal(0.0, 0.0008)

    y5 = 0.5 * (y2 + y10) + fly_noise
    df_wide = pd.DataFrame({"2Y": y2, "5Y": y5, "10Y": y10}, index=dates)
    repo = pd.Series(np.full(n, 1.0), index=dates)

    w_dates = dates[252:]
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

    wfo_cash = run_rolling_walk_forward(
        model_name="Cash WFO",
        df_wide_pct=df_wide,
        weights_df=weights_df,
        overnight_rate_pct=repo,
        train_years=4,
        recency_years=2,
        recency_weight=0.60,
        min_train_trades=1,
        defensive_mode="cash",
    )
    wfo_guard = run_rolling_walk_forward(
        model_name="Guard WFO",
        df_wide_pct=df_wide,
        weights_df=weights_df,
        overnight_rate_pct=repo,
        train_years=4,
        recency_years=2,
        recency_weight=0.60,
        min_train_trades=1,
        defensive_mode="realtime_regime_guard",
        guard_min_entry_z=2.0,
        guard_min_hurdle=5.0,
    )

    assert not bool(wfo_cash.fold_schedule_df.loc[2022, "Active"])
    assert int(wfo_cash.fold_schedule_df.loc[2022, "OOS_Trades"]) == 0

    assert bool(wfo_guard.fold_schedule_df.loc[2022, "Active"])
    assert wfo_guard.fold_schedule_df.loc[2022, "Regime_Mode"] == "Guarded"
    assert float(wfo_guard.fold_schedule_df.loc[2022, "Selected_Entry_Z"]) >= 2.0
    assert float(wfo_guard.fold_schedule_df.loc[2022, "Selected_Hurdle_Mult"]) >= 5.0
    assert int(wfo_guard.oos_backtest.trades_df.shape[0]) >= 1
    assert "rt_cycle_alive" in wfo_guard.signals_oos_df.columns
    assert np.all(np.isfinite(wfo_guard.oos_backtest.daily_df["equity_eur"]))
