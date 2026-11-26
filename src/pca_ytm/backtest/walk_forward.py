"""Rolling Walk-Forward Optimization (WFO) with annual recalibration and defensive cash gating."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pca_ytm.backtest.engine import BacktestResult, run_butterfly_backtest
from pca_ytm.backtest.performance import compute_performance_metrics, run_cost_sensitivity_analysis
from pca_ytm.signals.butterfly_signal import build_butterfly_signals


@dataclass
class WalkForwardResult:
    """Container for chained out-of-sample WFO backtest and per-year parameter schedule."""

    model_name: str
    oos_backtest: BacktestResult
    fold_schedule_df: pd.DataFrame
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
    entry_z_grid: tuple[float, ...] = (1.75, 2.0, 2.25, 2.5),
    hurdle_grid: tuple[float, ...] = (3.0, 5.0, 7.0, 9.0),
    min_train_trades: int = 3,
    allow_defensive: bool = True,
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
    preceding `train_years` window [Y - train_years, Y - 1] maximizing sample-size-shrunk
    Sharpe = Sharpe_IS * sqrt(N / (N + 4)). If `allow_defensive=True` and no candidate
    achieves positive shrunk Sharpe, new entries are paused (cash mode) during year Y.
    """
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
    s_oos["wfo_hurdle"] = 7.0
    s_oos["wfo_active"] = True

    fold_rows: list[dict[str, object]] = []
    first_avail_str = base_sig.index.min().strftime("%Y-%m-%d")

    for yr in test_years:
        tr_start_yr = yr - train_years
        tr_start = f"{tr_start_yr}-01-01" if tr_start_yr > int(base_sig.index.min().year) else first_avail_str
        tr_end = f"{yr - 1}-12-31"
        te_start = f"{yr}-01-01"
        te_end = f"{yr}-12-31"

        best_score = -1e9
        best_pair = (2.0, 7.0)
        best_sharpe = 0.0
        best_trades = 0

        for z_e in entry_z_grid:
            for eta in hurdle_grid:
                bt_cand = grid_bts[(float(z_e), float(eta))]
                m_tr = compute_performance_metrics(bt_cand, start_date=tr_start, end_date=tr_end)
                n_tr = int(m_tr.get("Num_Trades", 0))
                if n_tr < min_train_trades:
                    continue
                sh = float(m_tr.get("Sharpe_Ratio", 0.0))
                score = sh * float(np.sqrt(n_tr / (n_tr + 4.0)))
                if score > best_score:
                    best_score = score
                    best_pair = (float(z_e), float(eta))
                    best_sharpe = sh
                    best_trades = n_tr

        active = True
        if allow_defensive and (best_score <= 0.0):
            active = False

        z_sel, eta_sel = best_pair
        yr_idx = s_oos.loc[te_start:te_end].index
        s_oos.loc[yr_idx, "wfo_entry_z"] = z_sel
        s_oos.loc[yr_idx, "wfo_hurdle"] = eta_sel
        s_oos.loc[yr_idx, "wfo_active"] = active

        if active and len(yr_idx) > 0:
            yr_sub = s_oos.loc[yr_idx]
            s_oos.loc[yr_idx, "can_enter"] = (
                yr_sub["raw_eligible"]
                & (yr_sub["z_score"].abs() >= z_sel)
                & (yr_sub["dislocation_bps"] >= eta_sel * yr_sub["rt_cost_bps"])
            )

        fold_rows.append(
            {
                "Test_Year": yr,
                "Train_Start": tr_start,
                "Train_End": tr_end,
                "Selected_Entry_Z": z_sel if active else np.nan,
                "Selected_Hurdle_Mult": eta_sel if active else np.nan,
                "Active": active,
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
    active_is = fold_df.loc[fold_df["Active"], "Train_Sharpe"].dropna()
    mean_active_is_sh = float(active_is.mean()) if not active_is.empty else 0.0
    oos_metrics = compute_performance_metrics(oos_bt)
    oos_sh = float(oos_metrics.get("Sharpe_Ratio", 0.0))
    wfe = float(oos_sh / mean_active_is_sh) if mean_active_is_sh > 1e-8 else 0.0

    return WalkForwardResult(
        model_name=model_name,
        oos_backtest=oos_bt,
        fold_schedule_df=fold_df,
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
        n_total = int(len(res.fold_schedule_df))
        rows.append(
            {
                "Model": name,
                "Active_Years": f"{n_active}/{n_total}",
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
