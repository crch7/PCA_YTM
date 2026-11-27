"""Performance evaluation, regime breakdown, ROBPCA veto ablation, and cost sensitivity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pca_ytm.backtest.engine import BacktestResult
from pca_ytm.utils.config import load_config


def compute_performance_metrics(
    bt_result: BacktestResult,
    start_date: str | None = None,
    end_date: str | None = None,
    half_spread_override: float | None = None,
) -> dict[str, float]:
    """Compute risk-adjusted performance and PnL attribution on financed excess returns.

    Important: daily_df['excess_return'] already deducts overnight repo financing (EONIA/EURSTR),
    so Sharpe Ratio is computed directly on excess returns without double-deducting risk-free rate.
    """
    df = bt_result.daily_df
    if start_date is not None or end_date is not None:
        df = df.loc[start_date:end_date]

    if df.empty:
        return {}

    cap = bt_result.initial_capital
    if half_spread_override is not None:
        costs = float(half_spread_override) * df["dv01_turnover"]
        net_pnl = df["gross_pnl"] - costs
    else:
        costs = df["transaction_cost"]
        net_pnl = df["net_pnl"]

    excess_ret = net_pnl / cap
    n_obs = len(excess_ret)
    total_net_pnl = float(net_pnl.sum())
    total_ret_pct = 100.0 * total_net_pnl / cap
    ann_ret_pct = 100.0 * float(excess_ret.mean()) * 252.0
    ann_vol_pct = 100.0 * float(excess_ret.std(ddof=1)) * np.sqrt(252.0)

    sharpe = (
        float(excess_ret.mean() / excess_ret.std(ddof=1) * np.sqrt(252.0))
        if float(excess_ret.std(ddof=1)) > 1e-12
        else 0.0
    )
    downside = np.minimum(excess_ret.to_numpy(dtype=float), 0.0)
    downside_std = float(np.sqrt(np.mean(downside**2)))
    sortino = (
        float(excess_ret.mean() / downside_std * np.sqrt(252.0))
        if downside_std > 1e-12
        else 0.0
    )

    cum_pnl = net_pnl.cumsum()
    dd_eur = cum_pnl - cum_pnl.cummax()
    max_dd_eur = float(dd_eur.min())
    max_dd_pct = 100.0 * max_dd_eur / cap
    calmar = float(ann_ret_pct / abs(max_dd_pct)) if abs(max_dd_pct) > 1e-12 else 0.0

    duty_cycle_pct = 100.0 * float((df["position_held"] != 0).mean())
    num_rebalances = int(df["rebalanced"].sum())
    total_turnover = float(df["dv01_turnover"].sum())
    total_costs = float(costs.sum())

    trades = bt_result.trades_df
    if not trades.empty and (start_date is not None or end_date is not None):
        mask = pd.Series(True, index=trades.index)
        if start_date is not None:
            mask &= pd.to_datetime(trades["entry_exec_date"]) >= pd.Timestamp(start_date)
        if end_date is not None:
            mask &= pd.to_datetime(trades["entry_exec_date"]) <= pd.Timestamp(end_date)
        trades = trades.loc[mask]

    num_trades = int(len(trades))
    if num_trades > 0:
        if half_spread_override is not None and bt_result.half_spread_bps > 0:
            scale_c = float(half_spread_override) / bt_result.half_spread_bps
            trade_net = trades["gross_pnl"] - trades["costs"] * scale_c
        else:
            trade_net = trades["net_pnl"]
        hit_ratio_pct = 100.0 * float((trade_net > 0.0).mean())
        gross_wins = float(trade_net[trade_net > 0.0].sum())
        gross_losses = abs(float(trade_net[trade_net < 0.0].sum()))
        profit_factor = float(gross_wins / gross_losses) if gross_losses > 1e-12 else float("inf")
        avg_hold_days = float(trades["holding_days"].mean())
    else:
        hit_ratio_pct = 0.0
        profit_factor = 0.0
        avg_hold_days = 0.0

    return {
        "Obs": float(n_obs),
        "Total_Net_PnL_(EUR)": total_net_pnl,
        "Total_Return_(%)": total_ret_pct,
        "Ann_Return_(%)": ann_ret_pct,
        "Ann_Vol_(%)": ann_vol_pct,
        "Sharpe_Ratio": sharpe,
        "Sortino_Ratio": sortino,
        "Calmar_Ratio": calmar,
        "Max_Drawdown_(%)": max_dd_pct,
        "Max_Drawdown_(EUR)": max_dd_eur,
        "Num_Trades": float(num_trades),
        "Duty_Cycle_(%)": duty_cycle_pct,
        "Avg_Hold_Days": avg_hold_days,
        "Hit_Ratio_(%)": hit_ratio_pct,
        "Profit_Factor": profit_factor,
        "Num_Rebalances": float(num_rebalances),
        "DV01_Turnover_(EUR/bp)": total_turnover,
        "Net_Carry_Rolldown_(EUR)": float(df["net_carry_rolldown"].sum()),
        "Repo_Financing_(EUR)": float(df["repo_financing_cost"].sum()),
        "Curve_Shift_PnL_(EUR)": float(df["curve_shift_pnl"].sum()),
        "Duration_PnL_(EUR)": float(df["duration_pnl"].sum()),
        "Convexity_PnL_(EUR)": float(df["convexity_pnl"].sum()),
        "Gross_PnL_(EUR)": float(df["gross_pnl"].sum()),
        "Transaction_Costs_(EUR)": total_costs,
    }


def build_strategy_comparison_table(
    results_by_model: dict[str, BacktestResult],
    regimes: dict[str, dict[str, str | None]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build full-sample and regime-by-regime strategy comparison tables."""
    if regimes is None:
        cfg = load_config("data.yaml")
        regimes = cfg["regimes"]

    full_rows: list[dict[str, object]] = []
    regime_rows: list[dict[str, object]] = []

    for model_name, bt_res in results_by_model.items():
        m_full = compute_performance_metrics(bt_res)
        full_rows.append({"Model": model_name, **m_full})

        for reg_key, spec in regimes.items():
            if reg_key == "full_sample":
                continue
            label = str(spec.get("label", reg_key))
            m_reg = compute_performance_metrics(
                bt_res,
                start_date=spec.get("start"),
                end_date=spec.get("end"),
            )
            if m_reg:
                regime_rows.append({"Regime": label, "Model": model_name, **m_reg})

    full_df = pd.DataFrame(full_rows).set_index("Model")
    regime_df = pd.DataFrame(regime_rows).set_index(["Regime", "Model"])
    return full_df, regime_df


def evaluate_veto_ablation(
    robpca_no_veto: BacktestResult,
    robpca_with_veto: BacktestResult,
    signals_robpca_veto: pd.DataFrame,
    entry_z: float = 2.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify the counterfactual impact of the (SD, OD) Bad-Leverage entry veto."""
    veto_mask = (signals_robpca_veto["vetoed_by_bad_leverage"]) & (
        signals_robpca_veto["z_score"].abs() >= entry_z
    )
    veto_dates = signals_robpca_veto.index[veto_mask]

    trades_no_veto = robpca_no_veto.trades_df
    if not trades_no_veto.empty:
        entry_sigs = pd.to_datetime(trades_no_veto["entry_signal_date"])
        blocked_trades = trades_no_veto[entry_sigs.isin(veto_dates)].copy()
    else:
        blocked_trades = pd.DataFrame()

    m_no = compute_performance_metrics(robpca_no_veto)
    m_with = compute_performance_metrics(robpca_with_veto)

    summary_df = pd.DataFrame(
        [
            {"Variant": "ROBPCA (No Veto)", **m_no},
            {"Variant": "ROBPCA (With Bad-Leverage Veto)", **m_with},
        ]
    ).set_index("Variant")

    counterfactual_stats = pd.DataFrame(
        [
            {
                "Vetoed_Candidate_Days": int(len(veto_dates)),
                "Counterfactual_Trades_Opened": int(len(blocked_trades)),
                "Counterfactual_Net_PnL_(EUR)": (
                    float(blocked_trades["net_pnl"].sum()) if not blocked_trades.empty else 0.0
                ),
                "Counterfactual_Mean_PnL_(EUR)": (
                    float(blocked_trades["net_pnl"].mean()) if not blocked_trades.empty else 0.0
                ),
                "Counterfactual_Hit_Ratio_(%)": (
                    100.0 * float((blocked_trades["net_pnl"] > 0.0).mean())
                    if not blocked_trades.empty
                    else 0.0
                ),
            }
        ]
    )
    return summary_df, counterfactual_stats


def run_cost_sensitivity_analysis(
    results_by_model: dict[str, BacktestResult],
    cost_grid_bps: list[float] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Sweep transaction half-spread c and compute exact breakeven cost c* (bps) per model."""
    if cost_grid_bps is None:
        cost_grid_bps = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

    rows: list[dict[str, object]] = []
    breakeven: dict[str, float] = {}

    for model_name, bt_res in results_by_model.items():
        gross_total = float(bt_res.daily_df["gross_pnl"].sum())
        total_turnover = float(bt_res.daily_df["dv01_turnover"].sum())
        if total_turnover > 1e-12 and gross_total > 0.0:
            breakeven[model_name] = float(gross_total / total_turnover)
        elif gross_total <= 0.0:
            breakeven[model_name] = 0.0
        else:
            breakeven[model_name] = float("inf")

        for c_bps in cost_grid_bps:
            m = compute_performance_metrics(bt_res, half_spread_override=float(c_bps))
            rows.append(
                {
                    "Model": model_name,
                    "Half_Spread_bps": float(c_bps),
                    "Total_Net_PnL_(EUR)": m["Total_Net_PnL_(EUR)"],
                    "Ann_Return_(%)": m["Ann_Return_(%)"],
                    "Sharpe_Ratio": m["Sharpe_Ratio"],
                    "Transaction_Costs_(EUR)": m["Transaction_Costs_(EUR)"],
                }
            )

    sens_df = pd.DataFrame(rows)
    breakeven_series = pd.Series(breakeven, name="Breakeven_Half_Spread_(bps)")
    return sens_df, breakeven_series


def summarize_exit_reasons(bt_result: BacktestResult) -> pd.DataFrame:
    """Aggregate trade-level outcomes by exit_reason for forensic diagnostics."""
    tdf = bt_result.trades_df
    if tdf.empty:
        return pd.DataFrame()

    grp = tdf.groupby("exit_reason").agg(
        Trades=("net_pnl", "count"),
        Avg_Hold_Days=("holding_days", "mean"),
        Avg_Rebalances=("rebalances", "mean"),
        Gross_PnL_EUR=("gross_pnl", "sum"),
        Costs_EUR=("costs", "sum"),
        Net_PnL_EUR=("net_pnl", "sum"),
        Gross_Hit_Pct=("gross_pnl", lambda s: 100.0 * float((s > 0.0).mean())),
        Net_Hit_Pct=("net_pnl", lambda s: 100.0 * float((s > 0.0).mean())),
    )
    grp.index.name = "Exit_Reason"
    return grp


def build_train_test_comparison_table(
    results_by_model: dict[str, BacktestResult],
    train_end: str = "2016-12-31",
    test_start: str = "2017-01-01",
) -> pd.DataFrame:
    """Build chronological Train (2005-2016), Out-of-Sample Test (2017-2026), and Full tables."""
    splits = [
        (f"Train (2005–{train_end[:4]})", None, train_end),
        (f"Test OOS ({test_start[:4]}–Present)", test_start, None),
        ("Full Sample (2005–Present)", None, None),
    ]
    rows: list[dict[str, object]] = []
    for split_label, s_dt, e_dt in splits:
        for model_name, bt_res in results_by_model.items():
            m = compute_performance_metrics(bt_res, start_date=s_dt, end_date=e_dt)
            if m:
                rows.append({"Split": split_label, "Model": model_name, **m})
    return pd.DataFrame(rows).set_index(["Split", "Model"])
