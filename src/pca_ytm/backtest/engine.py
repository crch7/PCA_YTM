"""Event-driven butterfly backtesting engine with execution delay, repo financing, and locked-weight exits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pca_ytm.curve.construction import TENOR_TO_YEARS
from pca_ytm.risk.pricing import (
    decompose_financed_leg_pnl,
    evaluate_curve_at_maturity_pct,
    get_tenor_years_array,
    notional_from_dv01_budget,
    zcb_dv01_from_yield_pct,
)


@dataclass
class BacktestResult:
    """Container for daily backtest accounting and trade-level execution logs."""

    model_name: str
    initial_capital: float
    half_spread_bps: float
    daily_df: pd.DataFrame
    trades_df: pd.DataFrame


def run_butterfly_backtest(
    model_name: str,
    df_wide_pct: pd.DataFrame,
    signals_df: pd.DataFrame,
    overnight_rate_pct: pd.Series,
    nss_params_df: pd.DataFrame | None = None,
    legs: tuple[str, str, str] = ("2Y", "5Y", "10Y"),
    initial_capital: float = 100_000.0,
    target_annual_vol: float = 0.05,
    dv01_bounds: tuple[float, float] = (25.0, 200.0),
    entry_z: float = 2.0,
    exit_z: float = 0.25,
    stop_z: float = 3.5,
    time_stop_mult: float = 3.0,
    no_rebalance_band: float = 0.05,
    half_spread_bps: float = 0.15,
    lock_exit_weights: bool = False,
    exit_z_window: int = 126,
) -> BacktestResult:
    """Run a strict no-look-ahead (execution_delay=1) financed ZCB butterfly backtest.

    When lock_exit_weights=True (V2 mode), exit and stop Z-scores for an open position are
    evaluated on the spread projected with the trade's locked entry weights d_{t_open},
    preventing rolling eigenvector jitter from triggering phantom stops or premature exits.
    """
    common_dates = signals_df.index.intersection(df_wide_pct.index).sort_values()
    if len(common_dates) < 3:
        raise ValueError("Need at least 3 aligned trading dates to run backtest.")

    sig_aligned = signals_df.loc[common_dates]
    wide_full_sorted = df_wide_pct.sort_index()
    wide_leg_bps_full = wide_full_sorted[list(legs)].to_numpy(dtype=float) * 100.0
    full_date_to_idx = {d: idx for idx, d in enumerate(wide_full_sorted.index)}

    wide_aligned = df_wide_pct.loc[common_dates]
    repo_aligned = overnight_rate_pct.reindex(common_dates).ffill().bfill().to_numpy(dtype=float)

    all_tenors = list(wide_aligned.columns)
    all_tenor_years = get_tenor_years_array(all_tenors)
    wide_arr = wide_aligned.to_numpy(dtype=float)

    nss_cols = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]
    if nss_params_df is not None:
        nss_aligned = nss_params_df.reindex(common_dates).ffill().bfill()[nss_cols]
        nss_arr = nss_aligned.to_numpy(dtype=float)
    else:
        nss_arr = None

    base_taus = np.array([TENOR_TO_YEARS[leg] for leg in legs], dtype=float)
    target_daily_dollar_vol = (initial_capital * target_annual_vol) / np.sqrt(252.0)

    z_arr = sig_aligned["z_score"].to_numpy(dtype=float)
    ds_arr = sig_aligned["d_S"].to_numpy(dtype=float)
    dl_arr = sig_aligned["d_L"].to_numpy(dtype=float)
    hl_arr = sig_aligned["half_life"].to_numpy(dtype=float)
    sig_vol_arr = sig_aligned["sigma_sizing_bps"].to_numpy(dtype=float)
    well_cond_arr = sig_aligned["well_conditioned"].to_numpy(dtype=bool)
    can_enter_arr = sig_aligned["can_enter"].to_numpy(dtype=bool)

    pos_dir = 0
    notionals = np.zeros(3, dtype=float)
    locked_d_vec = np.array([-0.5, 1.0, -0.5], dtype=float)
    taus = base_taus.copy()
    days_held = 0
    max_hold_days = 0
    pending_order: dict[str, object] | None = None

    trade_meta: dict[str, object] = {}
    trades_list: list[dict[str, object]] = []
    daily_rows: list[dict[str, object]] = []

    equity = float(initial_capital)
    n_dates = len(common_dates)

    for k in range(n_dates):
        dt = common_dates[k]
        nss_curr = nss_arr[k] if nss_arr is not None else None
        y_row_curr = wide_arr[k]

        # Step 1: Mark-to-market financed PnL over (t_{k-1}, t_k] for position held into day k.
        day_unfin_carry = 0.0
        day_repo_cost = 0.0
        day_net_carry = 0.0
        day_curve_pnl = 0.0
        day_duration_pnl = 0.0
        day_convexity_pnl = 0.0
        day_gross_pnl = 0.0
        active_pos_during_day = pos_dir

        if k > 0 and pos_dir != 0:
            delta_days = max(int((dt - common_dates[k - 1]).days), 1)
            dt_years = float(delta_days) / 365.25
            nss_prev = nss_arr[k - 1] if nss_arr is not None else None
            y_row_prev = wide_arr[k - 1]
            repo_prev = float(repo_aligned[k - 1])

            for j in range(3):
                tau_start = float(taus[j])
                tau_aged = max(tau_start - dt_years, 1e-6)
                y_start = evaluate_curve_at_maturity_pct(
                    tau_start, nss_row=nss_prev, yield_row_pct=y_row_prev, tenor_years=all_tenor_years
                )
                y_aged_prev = evaluate_curve_at_maturity_pct(
                    tau_aged, nss_row=nss_prev, yield_row_pct=y_row_prev, tenor_years=all_tenor_years
                )
                y_aged_curr = evaluate_curve_at_maturity_pct(
                    tau_aged, nss_row=nss_curr, yield_row_pct=y_row_curr, tenor_years=all_tenor_years
                )
                leg_pnl = decompose_financed_leg_pnl(
                    notional=float(notionals[j]),
                    tau_start=tau_start,
                    delta_days=delta_days,
                    yield_start_pct=y_start,
                    yield_aged_t_pct=y_aged_prev,
                    yield_aged_t1_pct=y_aged_curr,
                    repo_rate_pct=repo_prev,
                )
                day_unfin_carry += leg_pnl["unfinanced_carry_rolldown"]
                day_repo_cost += leg_pnl["repo_financing_cost"]
                day_net_carry += leg_pnl["net_carry_rolldown"]
                day_curve_pnl += leg_pnl["curve_shift_pnl"]
                day_duration_pnl += leg_pnl["duration_pnl"]
                day_convexity_pnl += leg_pnl["convexity_pnl"]
                day_gross_pnl += leg_pnl["total_gross_pnl"]

            taus = np.maximum(taus - dt_years, 1e-6)
            days_held += 1

            trade_meta["gross_pnl"] += day_gross_pnl
            trade_meta["net_carry_rolldown"] += day_net_carry
            trade_meta["repo_cost"] += day_repo_cost
            trade_meta["curve_pnl"] += day_curve_pnl

        # Step 2: Compute pre-execution closing yields & DV01s at t_k and execute pending_order.
        if pos_dir != 0 or pending_order is not None:
            y_close_k = np.array(
                [
                    evaluate_curve_at_maturity_pct(
                        float(taus[j]), nss_row=nss_curr, yield_row_pct=y_row_curr, tenor_years=all_tenor_years
                    )
                    for j in range(3)
                ],
                dtype=float,
            )
            unit_dv01_k = np.array(
                [float(zcb_dv01_from_yield_pct(y_close_k[j], float(taus[j]))) for j in range(3)],
                dtype=float,
            )
            dv01_pre = notionals * unit_dv01_k
        else:
            y_close_k = np.zeros(3, dtype=float)
            unit_dv01_k = np.zeros(3, dtype=float)
            dv01_pre = np.zeros(3, dtype=float)

        dv01_turnover = 0.0
        rebalanced_today = False
        trade_action = "none"

        if pending_order is not None:
            action = pending_order["action"]
            if action == "open":
                taus = base_taus.copy()
                y_exec = np.array(
                    [
                        evaluate_curve_at_maturity_pct(
                            float(taus[j]),
                            nss_row=nss_curr,
                            yield_row_pct=y_row_curr,
                            tenor_years=all_tenor_years,
                        )
                        for j in range(3)
                    ],
                    dtype=float,
                )
                unit_dv01_exec = np.array(
                    [float(zcb_dv01_from_yield_pct(y_exec[j], float(taus[j]))) for j in range(3)],
                    dtype=float,
                )
                direction = int(pending_order["direction"])
                belly_budget = float(pending_order["belly_budget"])
                locked_d_vec = np.array(
                    [float(pending_order["d_S"]), 1.0, float(pending_order["d_L"])],
                    dtype=float,
                )
                target_dv01 = float(direction) * belly_budget * locked_d_vec
                notionals = np.array(
                    [
                        notional_from_dv01_budget(float(target_dv01[j]), float(y_exec[j]), float(taus[j]))
                        for j in range(3)
                    ],
                    dtype=float,
                )
                dv01_turnover = float(np.sum(np.abs(target_dv01)))
                pos_dir = direction
                days_held = 0
                max_hold_days = int(pending_order["max_hold_days"])
                trade_action = "open"
                trade_cost = half_spread_bps * dv01_turnover

                trade_meta = {
                    "entry_signal_date": pending_order["signal_date"],
                    "entry_exec_date": dt,
                    "direction": pos_dir,
                    "entry_z": float(pending_order["signal_z"]),
                    "entry_half_life": float(pending_order["signal_hl"]),
                    "max_hold_days": max_hold_days,
                    "initial_belly_dv01": belly_budget,
                    "rebalances": 0,
                    "gross_pnl": 0.0,
                    "net_carry_rolldown": 0.0,
                    "repo_cost": 0.0,
                    "curve_pnl": 0.0,
                    "costs": trade_cost,
                }
                unit_dv01_k = unit_dv01_exec

            elif action == "close":
                dv01_turnover = float(np.sum(np.abs(dv01_pre)))
                close_cost = half_spread_bps * dv01_turnover
                trade_meta["costs"] += close_cost
                trade_meta["exit_signal_date"] = pending_order["signal_date"]
                trade_meta["exit_exec_date"] = dt
                trade_meta["exit_z"] = float(pending_order["signal_z"])
                trade_meta["exit_reason"] = str(pending_order["reason"])
                trade_meta["holding_days"] = int(days_held)
                trade_meta["net_pnl"] = float(trade_meta["gross_pnl"] - trade_meta["costs"])
                trades_list.append(trade_meta)

                pos_dir = 0
                notionals = np.zeros(3, dtype=float)
                taus = base_taus.copy()
                days_held = 0
                max_hold_days = 0
                trade_meta = {}
                trade_action = f"close_{pending_order['reason']}"

            elif action == "rebalance":
                belly_dv01_abs = abs(float(dv01_pre[1]))
                target_dv01_s = float(pos_dir) * belly_dv01_abs * float(pending_order["d_S"])
                target_dv01_l = float(pos_dir) * belly_dv01_abs * float(pending_order["d_L"])
                new_n_s = notional_from_dv01_budget(target_dv01_s, float(y_close_k[0]), float(taus[0]))
                new_n_l = notional_from_dv01_budget(target_dv01_l, float(y_close_k[2]), float(taus[2]))

                dv01_turnover = abs(target_dv01_s - float(dv01_pre[0])) + abs(
                    target_dv01_l - float(dv01_pre[2])
                )
                reb_cost = half_spread_bps * dv01_turnover
                notionals[0] = new_n_s
                notionals[2] = new_n_l
                locked_d_vec = np.array(
                    [float(pending_order["d_S"]), 1.0, float(pending_order["d_L"])],
                    dtype=float,
                )
                trade_meta["rebalances"] += 1
                trade_meta["costs"] += reb_cost
                rebalanced_today = True
                trade_action = "rebalance"

            pending_order = None

        day_cost = half_spread_bps * dv01_turnover
        day_net_pnl = day_gross_pnl - day_cost
        equity += day_net_pnl
        dv01_post = notionals * unit_dv01_k

        # Step 3: Decide next-day order at close of t_k using only information available at t_k.
        if k < n_dates - 1:
            z_k = float(z_arr[k])
            if pos_dir == 0:
                if bool(can_enter_arr[k]) and abs(z_k) >= entry_z:
                    direction = 1 if z_k >= entry_z else -1
                    raw_budget = target_daily_dollar_vol / float(sig_vol_arr[k])
                    belly_budget = float(np.clip(raw_budget, dv01_bounds[0], dv01_bounds[1]))
                    hl_k = float(hl_arr[k])
                    max_h = max(1, int(np.ceil(time_stop_mult * hl_k)))
                    pending_order = {
                        "action": "open",
                        "direction": direction,
                        "belly_budget": belly_budget,
                        "d_S": float(ds_arr[k]),
                        "d_L": float(dl_arr[k]),
                        "max_hold_days": max_h,
                        "signal_date": dt,
                        "signal_z": z_k,
                        "signal_hl": hl_k,
                    }
            else:
                if lock_exit_weights:
                    w_idx = full_date_to_idx[dt]
                    start_w = max(0, w_idx - exit_z_window + 1)
                    s_locked = wide_leg_bps_full[start_w : w_idx + 1] @ locked_d_vec
                    med_l = float(np.median(s_locked))
                    mad_l = float(1.4826 * np.median(np.abs(s_locked - med_l)))
                    scale_l = (
                        max(float(np.std(s_locked, ddof=1)), 0.01)
                        if mad_l < 1e-3 and len(s_locked) > 1
                        else max(mad_l, 0.01)
                    )
                    z_eval = float((s_locked[-1] - med_l) / scale_l)
                else:
                    z_eval = z_k

                exit_reason: str | None = None
                if (pos_dir == 1 and z_eval <= exit_z) or (pos_dir == -1 and z_eval >= -exit_z):
                    exit_reason = "take_profit"
                elif (pos_dir == 1 and z_eval >= stop_z) or (pos_dir == -1 and z_eval <= -stop_z):
                    exit_reason = "stop_loss"
                elif days_held >= max_hold_days:
                    exit_reason = "time_stop"

                if exit_reason is not None:
                    pending_order = {
                        "action": "close",
                        "reason": exit_reason,
                        "signal_date": dt,
                        "signal_z": z_eval,
                    }
                elif bool(well_cond_arr[k]) and abs(float(dv01_post[1])) > 1e-8:
                    d_s_actual = float(dv01_post[0] / dv01_post[1])
                    d_l_actual = float(dv01_post[2] / dv01_post[1])
                    drift = max(abs(float(ds_arr[k]) - d_s_actual), abs(float(dl_arr[k]) - d_l_actual))
                    if drift > no_rebalance_band:
                        pending_order = {
                            "action": "rebalance",
                            "d_S": float(ds_arr[k]),
                            "d_L": float(dl_arr[k]),
                            "signal_date": dt,
                        }

        daily_rows.append(
            {
                "date": dt,
                "position_held": active_pos_during_day,
                "position_eod": pos_dir,
                "trade_action": trade_action,
                "rebalanced": rebalanced_today,
                "dv01_2Y": float(dv01_post[0]),
                "dv01_5Y": float(dv01_post[1]),
                "dv01_10Y": float(dv01_post[2]),
                "dv01_turnover": dv01_turnover,
                "unfinanced_carry_rolldown": day_unfin_carry,
                "repo_financing_cost": day_repo_cost,
                "net_carry_rolldown": day_net_carry,
                "curve_shift_pnl": day_curve_pnl,
                "duration_pnl": day_duration_pnl,
                "convexity_pnl": day_convexity_pnl,
                "gross_pnl": day_gross_pnl,
                "transaction_cost": day_cost,
                "net_pnl": day_net_pnl,
                "excess_return": day_net_pnl / initial_capital,
                "equity_eur": equity,
            }
        )

    daily_df = pd.DataFrame(daily_rows).set_index("date")
    daily_df["cum_net_pnl"] = daily_df["net_pnl"].cumsum()
    daily_df["cum_max_equity"] = daily_df["equity_eur"].cummax()
    daily_df["drawdown_eur"] = daily_df["equity_eur"] - daily_df["cum_max_equity"]
    daily_df["drawdown_pct"] = 100.0 * daily_df["drawdown_eur"] / initial_capital

    trades_df = pd.DataFrame(trades_list)
    return BacktestResult(
        model_name=model_name,
        initial_capital=initial_capital,
        half_spread_bps=half_spread_bps,
        daily_df=daily_df,
        trades_df=trades_df,
    )
