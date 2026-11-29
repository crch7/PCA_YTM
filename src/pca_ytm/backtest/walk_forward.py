"""Rolling Walk-Forward Optimization (WFO) with recency memory and real-time cycle adaptation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pca_ytm.backtest.engine import BacktestResult, run_butterfly_backtest
from pca_ytm.backtest.performance import compute_performance_metrics, run_cost_sensitivity_analysis
from pca_ytm.signals.butterfly_signal import build_butterfly_signals


@dataclass
class WalkForwardResult:
    """Container for chained out-of-sample WFO backtest, daily signals, and fold schedule."""

    model_name: str
    oos_backtest: BacktestResult
    fold_schedule_df: pd.DataFrame
    signals_oos_df: pd.DataFrame
    mean_active_is_sharpe: float
    oos_sharpe: float
    wfe_ratio: float


def run_rolling_walk_forward(
    model_name: str,
    df_wide_pct: pd.DataFrame,
    weights_df: pd.DataFrame,
    overnight_rate_pct: pd.Series,
    nss_params_df: pd.DataFrame | None = None,
    legs: tuple[str, str, str] = ("2Y", "5Y", "10Y"),
    w_ou: int = 252,
    w_z: int = 126,
    train_years: int = 4,
    recency_years: int = 2,
    recency_weight: float = 0.0,
    entry_z_grid: tuple[float, ...] = (1.75, 2.0, 2.25, 2.5),
    hurdle_grid: tuple[float, ...] = (3.0, 5.0, 7.0, 9.0),
    min_train_trades: int = 3,
    allow_defensive: bool = True,
    defensive_mode: str | None = None,
    guard_min_entry_z: float = 2.0,
    guard_min_hurdle: float = 5.0,
    min_scale_z_bps: float = 1.20,
    min_sigma_sizing_bps: float = 0.85,
    min_short_vol_63d_bps: float = 3.00,
    exit_z: float = 0.25,
    stop_z: float = 6.0,
    time_stop_mult: float = 3.0,
    half_spread_bps: float = 0.15,
    initial_capital: float = 100_000.0,
    target_annual_vol: float = 0.05,
    dv01_bounds: tuple[float, float] = (25.0, 200.0),
) -> WalkForwardResult:
    """Run annual rolling walk-forward optimization (W_train years -> 1-year OOS test).

    For each calendar test year Y, selects (entry_z, hurdle_mult) exclusively over the
    preceding `train_years` window [Y - train_years, Y - 1] (optionally blending a
    recent subwindow [Y - recency_years, Y - 1] via `recency_weight`) maximizing
    sample-size-shrunk Sharpe = Sharpe_IS * sqrt(N / (N + 4)).

    Defensive handling when the best training score <= 0:
    - `"realtime_regime_guard"`: keeps year Y enabled under prudent parameter floors
      (`guard_min_entry_z`, `guard_min_hurdle`) and unlocks entries on any day t where
      strictly causal market-cycle volatility wakes up (`rt_cycle_alive`).
    - `"cash"`: disables new entries during year Y.
    - `"none"`: trades with the selected parameters unconditionally.
    """
    resolved_mode = (
        defensive_mode
        if defensive_mode is not None
        else ("cash" if allow_defensive else "none")
    )
    if resolved_mode not in {"realtime_regime_guard", "cash", "none"}:
        raise ValueError(
            f"Unsupported defensive_mode={resolved_mode!r}. "
            "Expected 'realtime_regime_guard', 'cash', or 'none'."
        )

    base_sig = build_butterfly_signals(
        df_wide_pct=df_wide_pct,
        weights_df=weights_df,
        legs=legs,
        w_ou=w_ou,
        w_z=w_z,
        max_half_life=45.0,
        use_bad_leverage_veto=False,
        rt_cost_hurdle_multiple=0.0,
        half_spread_bps=half_spread_bps,
    )

    first_full_year = int(base_sig.index.min().year) + (
        1 if base_sig.index.min().month > 3 else 0
    )
    start_test_year = first_full_year + train_years
    end_test_year = int(base_sig.index.max().year)
    if start_test_year > end_test_year:
        raise ValueError(
            f"Not enough history for train_years={train_years}: "
            f"start_test_year={start_test_year} > end_test_year={end_test_year}."
        )
    test_years = list(range(start_test_year, end_test_year + 1))

    # Precompute deterministic candidate grid backtests once for fast fold scoring.
    grid_bts: dict[tuple[float, float], BacktestResult] = {}
    for z_e in entry_z_grid:
        for eta in hurdle_grid:
            s_cand = base_sig.copy()
            s_cand["can_enter"] = s_cand["raw_eligible"] & (
                s_cand["dislocation_bps"] >= float(eta) * s_cand["rt_cost_bps"]
            )
            grid_bts[(float(z_e), float(eta))] = run_butterfly_backtest(
                model_name=f"{model_name}_{z_e}_{eta}",
                df_wide_pct=df_wide_pct,
                signals_df=s_cand,
                overnight_rate_pct=overnight_rate_pct,
                nss_params_df=nss_params_df,
                legs=legs,
                initial_capital=initial_capital,
                target_annual_vol=target_annual_vol,
                dv01_bounds=dv01_bounds,
                entry_z=float(z_e),
                exit_z=exit_z,
                stop_z=stop_z,
                time_stop_mult=time_stop_mult,
                no_rebalance_band=999.0,
                half_spread_bps=half_spread_bps,
                lock_exit_weights=True,
                exit_z_window=w_z,
            )

    oos_mask = base_sig.index >= pd.Timestamp(f"{start_test_year}-01-01")
    s_oos = base_sig.loc[oos_mask].copy()
    s_oos["can_enter"] = False
    s_oos["wfo_entry_z"] = 2.0
    s_oos["wfo_hurdle"] = 5.0
    s_oos["wfo_active"] = True
    s_oos["wfo_regime_mode"] = "Normal"

    # Strictly causal real-time market cycle activity indicator computed at close t.
    short_vol_63 = (
        df_wide_pct[legs[0]]
        .diff()
        .rolling(63)
        .std()
        .reindex(s_oos.index)
        .fillna(0.0)
        * 100.0
    )
    rt_cycle_alive = (
        (s_oos["scale_z_bps"] >= min_scale_z_bps)
        | (s_oos["sigma_sizing_bps"] >= min_sigma_sizing_bps)
        | (short_vol_63 >= min_short_vol_63d_bps)
    )
    s_oos["short_leg_vol_63d_bps"] = short_vol_63
    s_oos["rt_cycle_alive"] = rt_cycle_alive

    fold_rows: list[dict[str, object]] = []
    first_avail_str = base_sig.index.min().strftime("%Y-%m-%d")

    for yr in test_years:
        tr_start_yr = yr - train_years
        tr_start_rec_yr = yr - recency_years
        tr_start = (
            f"{tr_start_yr}-01-01"
            if tr_start_yr > int(base_sig.index.min().year)
            else first_avail_str
        )
        tr_start_rec = (
            f"{tr_start_rec_yr}-01-01"
            if tr_start_rec_yr > int(base_sig.index.min().year)
            else first_avail_str
        )
        tr_end = f"{yr - 1}-12-31"
        te_start = f"{yr}-01-01"
        te_end = f"{yr}-12-31"

        best_score = -1e9
        best_pair = (float(min(max(guard_min_entry_z, min(entry_z_grid)), max(entry_z_grid))), float(min(max(guard_min_hurdle, min(hurdle_grid)), max(hurdle_grid))))
        best_sharpe = 0.0
        best_trades = 0

        for z_e in entry_z_grid:
            for eta in hurdle_grid:
                bt_cand = grid_bts[(float(z_e), float(eta))]
                m4 = compute_performance_metrics(bt_cand, start_date=tr_start, end_date=tr_end)
                n4 = int(m4.get("Num_Trades", 0))
                if n4 < min_train_trades:
                    continue
                sh4_raw = float(m4.get("Sharpe_Ratio", 0.0))
                sh4 = sh4_raw * float(np.sqrt(n4 / (n4 + 4.0)))
                if recency_weight > 0.0:
                    m2 = compute_performance_metrics(bt_cand, start_date=tr_start_rec, end_date=tr_end)
                    n2 = int(m2.get("Num_Trades", 0))
                    sh2 = (
                        float(m2.get("Sharpe_Ratio", 0.0)) * float(np.sqrt(n2 / (n2 + 2.0)))
                        if n2 >= 1
                        else sh4
                    )
                    score = (1.0 - recency_weight) * sh4 + recency_weight * sh2
                else:
                    score = sh4

                if score > best_score:
                    best_score = score
                    best_pair = (float(z_e), float(eta))
                    best_sharpe = sh4_raw
                    best_trades = n4

        z_sel, eta_sel = best_pair
        yr_idx = s_oos.loc[te_start:te_end].index
        yr_sub = s_oos.loc[yr_idx]

        if resolved_mode == "cash":
            active = best_score > 0.0
            regime_mode = "Normal" if active else "CASH"
            eff_z, eff_eta = z_sel, eta_sel
            if active and len(yr_idx) > 0:
                s_oos.loc[yr_idx, "can_enter"] = (
                    yr_sub["raw_eligible"]
                    & (yr_sub["z_score"].abs() >= eff_z)
                    & (yr_sub["dislocation_bps"] >= eff_eta * yr_sub["rt_cost_bps"])
                )
        elif resolved_mode == "realtime_regime_guard":
            active = True
            is_normal = best_score > 0.0
            regime_mode = "Normal" if is_normal else "Guarded"
            eff_z = z_sel if is_normal else max(z_sel, guard_min_entry_z)
            eff_eta = eta_sel if is_normal else max(eta_sel, guard_min_hurdle)
            if len(yr_idx) > 0:
                cond = (
                    yr_sub["raw_eligible"]
                    & (yr_sub["z_score"].abs() >= eff_z)
                    & (yr_sub["dislocation_bps"] >= eff_eta * yr_sub["rt_cost_bps"])
                )
                if not is_normal:
                    cond = cond & rt_cycle_alive.loc[yr_idx]
                s_oos.loc[yr_idx, "can_enter"] = cond
        else:
            active = True
            regime_mode = "Normal"
            eff_z, eff_eta = z_sel, eta_sel
            if len(yr_idx) > 0:
                s_oos.loc[yr_idx, "can_enter"] = (
                    yr_sub["raw_eligible"]
                    & (yr_sub["z_score"].abs() >= eff_z)
                    & (yr_sub["dislocation_bps"] >= eff_eta * yr_sub["rt_cost_bps"])
                )

        s_oos.loc[yr_idx, "wfo_entry_z"] = eff_z
        s_oos.loc[yr_idx, "wfo_hurdle"] = eff_eta
        s_oos.loc[yr_idx, "wfo_active"] = active
        s_oos.loc[yr_idx, "wfo_regime_mode"] = regime_mode

        rt_alive_pct = float(100.0 * rt_cycle_alive.loc[yr_idx].mean()) if len(yr_idx) > 0 else 0.0
        fold_rows.append(
            {
                "Test_Year": yr,
                "Train_Start": tr_start,
                "Train_End": tr_end,
                "Regime_Mode": regime_mode,
                "Selected_Entry_Z": eff_z if active else np.nan,
                "Selected_Hurdle_Mult": eff_eta if active else np.nan,
                "Raw_Selected_Entry_Z": z_sel,
                "Raw_Selected_Hurdle_Mult": eta_sel,
                "Active": active,
                "RT_Alive_(%)": rt_alive_pct,
                "Train_Sharpe": best_sharpe if best_trades >= min_train_trades else np.nan,
                "Train_Shrunk_Score": best_score if best_trades >= min_train_trades else np.nan,
                "Train_Trades": best_trades,
            }
        )

    # Execute ONE continuous OOS backtest across [start_test_year..end_test_year] so positions
    # open across December 31 carry seamlessly without artificial year-end liquidations.
    oos_bt = run_butterfly_backtest(
        model_name=model_name,
        df_wide_pct=df_wide_pct,
        signals_df=s_oos,
        overnight_rate_pct=overnight_rate_pct,
        nss_params_df=nss_params_df,
        legs=legs,
        initial_capital=initial_capital,
        target_annual_vol=target_annual_vol,
        dv01_bounds=dv01_bounds,
        entry_z=float(min(entry_z_grid)),
        exit_z=exit_z,
        stop_z=stop_z,
        time_stop_mult=time_stop_mult,
        no_rebalance_band=999.0,
        half_spread_bps=half_spread_bps,
        lock_exit_weights=True,
        exit_z_window=w_z,
    )

    # Populate realized annual OOS PnL & trade counts per fold.
    for row in fold_rows:
        yr = int(row["Test_Year"])
        m_yr = compute_performance_metrics(oos_bt, start_date=f"{yr}-01-01", end_date=f"{yr}-12-31")
        row["OOS_Net_PnL_(EUR)"] = float(m_yr.get("Total_Net_PnL_(EUR)", 0.0))
        row["OOS_Trades"] = int(m_yr.get("Num_Trades", 0))

    fold_df = pd.DataFrame(fold_rows).set_index("Test_Year")
    normal_is = fold_df.loc[
        fold_df["Active"] & (fold_df["Regime_Mode"] == "Normal"), "Train_Sharpe"
    ].dropna()
    if normal_is.empty:
        normal_is = fold_df.loc[fold_df["Active"], "Train_Sharpe"].dropna()
    mean_active_is_sh = float(normal_is.mean()) if not normal_is.empty else 0.0
    oos_metrics = compute_performance_metrics(oos_bt)
    oos_sh = float(oos_metrics.get("Sharpe_Ratio", 0.0))
    wfe = float(oos_sh / mean_active_is_sh) if abs(mean_active_is_sh) > 1e-8 else 0.0

    return WalkForwardResult(
        model_name=model_name,
        oos_backtest=oos_bt,
        fold_schedule_df=fold_df,
        signals_oos_df=s_oos,
        mean_active_is_sharpe=mean_active_is_sh,
        oos_sharpe=oos_sh,
        wfe_ratio=wfe,
    )


def build_wfo_comparison_table(
    wfo_results: dict[str, WalkForwardResult],
) -> pd.DataFrame:
    """Build consolidated 100% Out-of-Sample Walk-Forward comparison table with WFE and breakeven c*."""
    bt_map = {name: res.oos_backtest for name, res in wfo_results.items()}
    _, breakeven = run_cost_sensitivity_analysis(bt_map)

    rows: list[dict[str, object]] = []
    for name, res in wfo_results.items():
        m = compute_performance_metrics(res.oos_backtest)
        n_active = int(res.fold_schedule_df["Active"].sum())
        n_normal = int((res.fold_schedule_df["Regime_Mode"] == "Normal").sum())
        n_total = int(len(res.fold_schedule_df))
        rows.append(
            {
                "Model": name,
                "Active_Years": f"{n_active}/{n_total}",
                "Normal_Years": f"{n_normal}/{n_total}",
                "Mean_IS_Sharpe": res.mean_active_is_sharpe,
                "OOS_Sharpe": res.oos_sharpe,
                "WFE_Ratio": res.wfe_ratio,
                "Total_Net_PnL_(EUR)": m["Total_Net_PnL_(EUR)"],
                "Gross_PnL_(EUR)": m["Gross_PnL_(EUR)"],
                "Transaction_Costs_(EUR)": m["Transaction_Costs_(EUR)"],
                "Max_Drawdown_(%)": m["Max_Drawdown_(%)"],
                "Num_Trades": int(m["Num_Trades"]),
                "Avg_Hold_Days": m["Avg_Hold_Days"],
                "Hit_Ratio_(%)": m["Hit_Ratio_(%)"],
                "Profit_Factor": m["Profit_Factor"],
                "Breakeven_c*_(bps)": float(breakeven.loc[name]),
            }
        )
    return pd.DataFrame(rows).set_index("Model")
