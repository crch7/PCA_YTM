"""Visualizations for PCA-neutral butterfly hedging, OU signals, backtest equity, and PnL attribution."""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from pca_ytm.backtest.engine import BacktestResult
from pca_ytm.backtest.walk_forward import WalkForwardResult
from pca_ytm.viz.curves import _shade_regimes

MODEL_COLORS = {
    "Naive": "#7f8c8d",
    "Naive V2": "#7f8c8d",
    "Naive WFO": "#7f8c8d",
    "Classic PCA": "#1f77b4",
    "Classic PCA V2": "#1f77b4",
    "Classic PCA WFO": "#1f77b4",
    "ROBPCA (No Veto)": "#8e44ad",
    "ROBPCA": "#d35400",
    "ROBPCA V2": "#d35400",
    "ROBPCA WFO": "#d35400",
    "ROBPCA V1": "#95a5a6",
    "ROBPCA (With Bad-Leverage Veto)": "#d35400",
}


def plot_dynamic_weights_and_factor_leakage(
    weights_dict: dict[str, pd.DataFrame],
    exposure_df: pd.DataFrame,
    signals_dict: dict[str, pd.DataFrame],
) -> plt.Figure:
    """Plot rolling wing hedge weights, ex-post factor variance leakage, and OU half-life."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig = plt.figure(figsize=(14.5, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.35, wspace=0.25)

    ax_w2 = fig.add_subplot(gs[0, 0])
    ax_w10 = fig.add_subplot(gs[0, 1], sharex=ax_w2)
    ax_leak = fig.add_subplot(gs[1, 0])
    ax_hl = fig.add_subplot(gs[1, 1])

    end_dt = max(df.index.max() for df in weights_dict.values())
    _shade_regimes(ax_w2, end_dt)
    _shade_regimes(ax_w10, end_dt)

    for model_name, w_df in weights_dict.items():
        color = MODEL_COLORS.get(model_name, "#2c3e50")
        ls = "--" if model_name == "Naive" else "-"
        lw = 1.6 if model_name == "ROBPCA" else 1.3
        ax_w2.plot(w_df.index, w_df["d_S"], label=model_name, color=color, linestyle=ls, linewidth=lw)
        ax_w10.plot(w_df.index, w_df["d_L"], label=model_name, color=color, linestyle=ls, linewidth=lw)

    ax_w2.set_title("Rolling Hedge Weight: 2Y Wing ($d_{2Y,t}$)", fontsize=11.5, fontweight="bold")
    ax_w2.set_ylabel("DV01 Ratio vs. 5Y ($d_{2Y}$)")
    ax_w2.legend(loc="lower left", fontsize=8.8)

    ax_w10.set_title("Rolling Hedge Weight: 10Y Wing ($d_{10Y,t}$)", fontsize=11.5, fontweight="bold")
    ax_w10.set_ylabel("DV01 Ratio vs. 5Y ($d_{10Y}$)")
    ax_w10.legend(loc="lower left", fontsize=8.8)

    for ax in (ax_w2, ax_w10):
        ax.xaxis.set_major_locator(mdates.YearLocator(3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Panel C (bottom-left): Ex-post factor variance share (PC1, PC2, PC3).
    models = list(exposure_df.index)
    x = np.arange(len(models))
    width = 0.25
    ax_leak.bar(
        x - width,
        exposure_df["VarShare_PC1_(%)"],
        width=width,
        label="PC1 (Level Leakage)",
        color="#c0392b",
        alpha=0.88,
    )
    ax_leak.bar(
        x,
        exposure_df["VarShare_PC2_(%)"],
        width=width,
        label="PC2 (Slope Leakage)",
        color="#2980b9",
        alpha=0.88,
    )
    ax_leak.bar(
        x + width,
        exposure_df["VarShare_PC3_(%)"],
        width=width,
        label="PC3 (Target Curvature)",
        color="#27ae60",
        alpha=0.88,
    )
    ax_leak.set_xticks(x)
    ax_leak.set_xticklabels(models, fontsize=9.5)
    ax_leak.set_ylabel("Ex-Post Variance Share (%)")
    ax_leak.set_title("Out-of-Sample Factor Exposure Decomposition", fontsize=11.5, fontweight="bold")
    ax_leak.legend(loc="upper left", fontsize=8.5)

    # Panel D (bottom-right): Distribution of finite OU half-lives across models.
    hl_records: list[dict[str, object]] = []
    for model_name, sig_df in signals_dict.items():
        finite_hl = sig_df["half_life"].replace([np.inf, -np.inf], np.nan).dropna()
        finite_hl = finite_hl[(finite_hl > 0.0) & (finite_hl <= 90.0)]
        for val in finite_hl:
            hl_records.append({"Model": model_name, "Half_Life": float(val)})
    if hl_records:
        hl_plot_df = pd.DataFrame(hl_records)
        palette = [MODEL_COLORS.get(m, "#2c3e50") for m in hl_plot_df["Model"].unique()]
        sns.boxplot(
            data=hl_plot_df,
            x="Model",
            y="Half_Life",
            hue="Model",
            palette=palette,
            legend=False,
            ax=ax_hl,
            width=0.45,
            showfliers=False,
        )
    ax_hl.axhline(2.0, color="#7f8c8d", linestyle="--", linewidth=1.0, label="Gatekeeper [2, 45] d")
    ax_hl.axhline(45.0, color="#7f8c8d", linestyle="--", linewidth=1.0)
    ax_hl.set_title("Rolling OU Half-Life ($t_{1/2}$, $W_{OU}=252$d)", fontsize=11.5, fontweight="bold")
    ax_hl.set_xlabel("")
    ax_hl.set_ylabel("Half-Life (Trading Days)")
    ax_hl.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Dynamic Factor Hedging: Wing Weights, Ex-Post Immunization, and OU Mean-Reversion",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    return fig


def plot_signal_and_bad_leverage_veto(
    signals_robpca: pd.DataFrame,
    bt_robpca: BacktestResult,
    entry_z: float = 2.0,
    exit_z: float = 0.25,
    stop_z: float = 3.5,
) -> plt.Figure:
    """Plot ROBPCA local spread, robust MAD Z-score, executed trades, and Bad-Leverage vetoes."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax_s, ax_z) = plt.subplots(2, 1, figsize=(14.0, 7.6), sharex=True)

    _shade_regimes(ax_s, signals_robpca.index.max())
    _shade_regimes(ax_z, signals_robpca.index.max())

    ax_s.plot(
        signals_robpca.index,
        signals_robpca["S_t_bps"],
        color="#2c3e50",
        linewidth=1.1,
        label=r"$S_t^{(t)}$ (ROBPCA-Neutral Spread, bps)",
    )
    ax_s.plot(
        signals_robpca.index,
        signals_robpca["med_63_bps"],
        color="#d35400",
        linewidth=1.0,
        linestyle="--",
        alpha=0.85,
        label=r"$\mathrm{Median}_{63}$",
    )
    ax_s.set_title(
        "ROBPCA-Neutral 2Y–5Y–10Y Butterfly Spread & Tactical Equilibrium",
        fontsize=11.8,
        fontweight="bold",
    )
    ax_s.set_ylabel("Spread (bps)")
    ax_s.legend(loc="upper right", fontsize=8.8)

    ax_z.plot(
        signals_robpca.index,
        signals_robpca["z_score"],
        color="#34495e",
        linewidth=1.0,
        alpha=0.85,
        label="Robust MAD Z-Score",
    )
    for lvl, col, lbl in [
        (entry_z, "#27ae60", f"Entry (±{entry_z})"),
        (-entry_z, "#27ae60", None),
        (stop_z, "#c0392b", f"Stop-Loss (±{stop_z})"),
        (-stop_z, "#c0392b", None),
        (exit_z, "#7f8c8d", f"Exit (±{exit_z})"),
        (-exit_z, "#7f8c8d", None),
    ]:
        ax_z.axhline(lvl, color=col, linestyle="--", linewidth=0.95, alpha=0.8, label=lbl)
    ax_z.axhline(0.0, color="black", linewidth=0.7, alpha=0.5)

    veto_df = signals_robpca[
        signals_robpca["vetoed_by_bad_leverage"] & (signals_robpca["z_score"].abs() >= entry_z)
    ]
    if not veto_df.empty:
        ax_z.scatter(
            veto_df.index,
            veto_df["z_score"],
            color="#e74c3c",
            marker="X",
            s=52,
            zorder=5,
            label=f"Bad-Leverage Vetoed Signals (n={len(veto_df)})",
        )

    trades = bt_robpca.trades_df
    if not trades.empty:
        sig_dates = pd.to_datetime(trades["entry_signal_date"])
        long_m = trades["direction"] > 0
        short_m = trades["direction"] < 0
        if long_m.any():
            ax_z.scatter(
                sig_dates[long_m],
                trades.loc[long_m, "entry_z"],
                color="#27ae60",
                marker="^",
                s=42,
                zorder=4,
                label="Executed Long Entry",
            )
        if short_m.any():
            ax_z.scatter(
                sig_dates[short_m],
                trades.loc[short_m, "entry_z"],
                color="#2980b9",
                marker="v",
                s=42,
                zorder=4,
                label="Executed Short Entry",
            )

    ax_z.set_ylim(-6.0, 6.0)
    ax_z.set_title(
        "Robust Z-Score Signal, Executed Entries, and (SD, OD) Bad-Leverage Vetoes",
        fontsize=11.8,
        fontweight="bold",
    )
    ax_z.set_ylabel("Z-Score")
    ax_z.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_z.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_z.legend(loc="upper right", ncol=3, fontsize=8.3)

    plt.tight_layout()
    return fig


def plot_equity_curves_and_drawdowns(
    results_by_model: dict[str, BacktestResult],
) -> plt.Figure:
    """Plot cumulative net excess PnL, drawdowns, and active DV01 allocation across models."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax_eq, ax_dd, ax_dv01) = plt.subplots(
        3,
        1,
        figsize=(14.0, 9.6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.45, 0.85, 0.75]},
    )

    end_dt = max(bt.daily_df.index.max() for bt in results_by_model.values())
    for ax in (ax_eq, ax_dd, ax_dv01):
        _shade_regimes(ax, end_dt)

    for model_name, bt in results_by_model.items():
        df = bt.daily_df
        color = MODEL_COLORS.get(model_name, "#2c3e50")
        ls = ":" if "No Veto" in model_name else ("--" if model_name == "Naive" else "-")
        lw = 2.0 if "ROBPCA" in model_name and "No Veto" not in model_name else 1.5
        ret_pct = 100.0 * df["cum_net_pnl"] / bt.initial_capital

        ax_eq.plot(df.index, ret_pct, label=model_name, color=color, linestyle=ls, linewidth=lw)
        ax_dd.plot(df.index, df["drawdown_pct"], label=model_name, color=color, linestyle=ls, linewidth=1.3)
        if "No Veto" not in model_name:
            ax_dv01.plot(
                df.index,
                df["dv01_5Y"].abs(),
                label=model_name,
                color=color,
                linestyle=ls,
                linewidth=1.0,
                alpha=0.8,
            )

    ax_eq.axhline(0.0, color="black", linewidth=0.7, alpha=0.5)
    ax_eq.set_title(
        "Cumulative Net Excess Return (% of €100k Capital, Repo-Financed, c = 0.15 bps)",
        fontsize=12.0,
        fontweight="bold",
    )
    ax_eq.set_ylabel("Net Excess Return (%)")
    ax_eq.legend(loc="upper left", fontsize=9.0)

    ax_dd.set_title("Underwater Drawdown (%)", fontsize=11.0, fontweight="bold")
    ax_dd.set_ylabel("Drawdown (%)")

    ax_dv01.set_title("Active Belly Risk Allocation (|DV01 5Y|, EUR/bp)", fontsize=11.0, fontweight="bold")
    ax_dv01.set_ylabel("EUR / bp")
    ax_dv01.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_dv01.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    return fig


def plot_pnl_attribution_and_cost_sensitivity(
    full_perf_df: pd.DataFrame,
    cost_sens_df: pd.DataFrame,
    breakeven_series: pd.Series,
    base_half_spread: float = 0.15,
    period_label: str = "2005–2026",
) -> plt.Figure:
    """Plot cumulative PnL attribution decomposition and Sharpe sensitivity to half-spread c."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax_attr, ax_cost) = plt.subplots(1, 2, figsize=(14.4, 5.4))

    models = list(full_perf_df.index)
    x = np.arange(len(models))
    w = 0.20

    ax_attr.bar(
        x - 1.5 * w,
        full_perf_df["Net_Carry_Rolldown_(EUR)"],
        width=w,
        label="Net Carry + Roll-Down",
        color="#2980b9",
    )
    ax_attr.bar(
        x - 0.5 * w,
        full_perf_df["Curve_Shift_PnL_(EUR)"],
        width=w,
        label="Curve Shift (Dur + Conv)",
        color="#27ae60",
    )
    ax_attr.bar(
        x + 0.5 * w,
        -full_perf_df["Transaction_Costs_(EUR)"],
        width=w,
        label="Transaction Costs (-)",
        color="#c0392b",
    )
    ax_attr.bar(
        x + 1.5 * w,
        full_perf_df["Total_Net_PnL_(EUR)"],
        width=w,
        label="Total Net PnL",
        color="#2c3e50",
    )
    ax_attr.axhline(0.0, color="black", linewidth=0.8)
    ax_attr.set_xticks(x)
    ax_attr.set_xticklabels(models, rotation=15, ha="right", fontsize=9.0)
    ax_attr.set_ylabel("Cumulative PnL (EUR)")
    ax_attr.set_title(f"Exact Repo-Financed PnL Attribution ({period_label})", fontsize=11.5, fontweight="bold")
    ax_attr.legend(loc="best", fontsize=8.5)

    for model_name, grp in cost_sens_df.groupby("Model", sort=False):
        color = MODEL_COLORS.get(model_name, "#2c3e50")
        ls = ":" if "No Veto" in model_name else ("--" if model_name == "Naive" else "-")
        c_star = breakeven_series.get(model_name, np.nan)
        lbl = f"{model_name} (c*={c_star:.2f} bps)" if np.isfinite(c_star) else model_name
        ax_cost.plot(
            grp["Half_Spread_bps"],
            grp["Sharpe_Ratio"],
            marker="o",
            markersize=4.5,
            linewidth=1.8,
            linestyle=ls,
            color=color,
            label=lbl,
        )

    ax_cost.axhline(0.0, color="black", linewidth=0.9)
    ax_cost.axvline(
        base_half_spread,
        color="#7f8c8d",
        linestyle="--",
        linewidth=1.2,
        label=f"Base Half-Spread ({base_half_spread:.2f} bps)",
    )
    ax_cost.set_xlabel("Half-Spread Cost per Leg $c$ (bps of DV01)")
    ax_cost.set_ylabel("Net Excess Sharpe Ratio")
    ax_cost.set_title("Transaction Cost Sensitivity & Breakeven Half-Spread $c^*$", fontsize=11.5, fontweight="bold")
    ax_cost.legend(loc="upper right", fontsize=8.4)

    plt.tight_layout()
    return fig


def plot_v1_vs_v2_comparison(
    v1_reference: BacktestResult,
    v2_results: dict[str, BacktestResult],
    train_test_df: pd.DataFrame,
    v2_cost_sens_df: pd.DataFrame,
    v2_breakeven: pd.Series,
    split_date: str = "2017-01-01",
    base_half_spread: float = 0.15,
) -> plt.Figure:
    """Plot V2 equity curves with Train/OOS split, drawdowns, split PnL bars, and V2 breakeven c*."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig = plt.figure(figsize=(14.6, 9.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.24)

    ax_eq = fig.add_subplot(gs[0, :])
    ax_split = fig.add_subplot(gs[1, 0])
    ax_cost = fig.add_subplot(gs[1, 1])

    end_dt = max(bt.daily_df.index.max() for bt in v2_results.values())
    _shade_regimes(ax_eq, end_dt)

    # Plot V1 reference as subtle dotted baseline.
    df_v1 = v1_reference.daily_df
    ax_eq.plot(
        df_v1.index,
        100.0 * df_v1["cum_net_pnl"] / v1_reference.initial_capital,
        color="#95a5a6",
        linestyle=":",
        linewidth=1.4,
        label=f"{v1_reference.model_name} (V1 Baseline)",
    )

    for model_name, bt in v2_results.items():
        df = bt.daily_df
        color = MODEL_COLORS.get(model_name, "#2c3e50")
        ls = "--" if "Naive" in model_name else "-"
        lw = 2.2 if "PCA" in model_name else 1.5
        ret_pct = 100.0 * df["cum_net_pnl"] / bt.initial_capital
        ax_eq.plot(df.index, ret_pct, label=model_name, color=color, linestyle=ls, linewidth=lw)

    split_ts = pd.Timestamp(split_date)
    ax_eq.axvline(split_ts, color="#c0392b", linestyle="-.", linewidth=1.6, label="Train / Test OOS Split (2017-01-01)")
    ax_eq.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
    ax_eq.set_title(
        "Iteration V2 Cumulative Net Excess Return (% of €100k, Repo-Financed, c = 0.15 bps): In-Sample vs. Out-of-Sample",
        fontsize=11.8,
        fontweight="bold",
    )
    ax_eq.set_ylabel("Net Excess Return (%)")
    ax_eq.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_eq.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_eq.legend(loc="lower left", ncol=3, fontsize=8.8)

    # Panel B (bottom-left): Net PnL across Train, Test OOS, and Full Sample.
    piv_pnl = train_test_df["Total_Net_PnL_(EUR)"].unstack("Model")
    models_order = [m for m in v2_results.keys() if m in piv_pnl.columns]
    piv_pnl = piv_pnl[models_order]
    x = np.arange(len(piv_pnl.index))
    w = 0.25
    for idx, m_col in enumerate(models_order):
        offset = (idx - (len(models_order) - 1) / 2.0) * w
        ax_split.bar(
            x + offset,
            piv_pnl[m_col],
            width=w,
            color=MODEL_COLORS.get(m_col, "#2c3e50"),
            alpha=0.88,
            label=m_col,
        )
    ax_split.axhline(0.0, color="black", linewidth=0.8)
    ax_split.set_xticks(x)
    ax_split.set_xticklabels(piv_pnl.index, fontsize=9.0)
    ax_split.set_ylabel("Total Net PnL (EUR)")
    ax_split.set_title("V2 Net PnL: Train (2005–2016) vs. Test OOS (2017–2026)", fontsize=11.2, fontweight="bold")
    ax_split.legend(loc="best", fontsize=8.5)

    # Panel C (bottom-right): V2 Cost sensitivity and breakeven c*.
    for model_name, grp in v2_cost_sens_df.groupby("Model", sort=False):
        color = MODEL_COLORS.get(model_name, "#2c3e50")
        ls = "--" if "Naive" in model_name else "-"
        c_star = v2_breakeven.get(model_name, np.nan)
        lbl = f"{model_name} (c*={c_star:.2f} bps)" if np.isfinite(c_star) else model_name
        ax_cost.plot(
            grp["Half_Spread_bps"],
            grp["Sharpe_Ratio"],
            marker="o",
            markersize=4.5,
            linewidth=1.9,
            linestyle=ls,
            color=color,
            label=lbl,
        )
    ax_cost.axhline(0.0, color="black", linewidth=0.9)
    ax_cost.axvline(
        base_half_spread,
        color="#7f8c8d",
        linestyle="--",
        linewidth=1.2,
        label=f"Market Half-Spread ({base_half_spread:.2f} bps)",
    )
    ax_cost.set_xlabel("Half-Spread Cost per Leg $c$ (bps of DV01)")
    ax_cost.set_ylabel("Net Excess Sharpe Ratio")
    ax_cost.set_title("V2 Cost Sensitivity & Breakeven Half-Spread $c^*$", fontsize=11.2, fontweight="bold")
    ax_cost.legend(loc="upper right", fontsize=8.4)

    return fig


def plot_wfo_trading_activity(
    wfo_results: dict[str, WalkForwardResult],
    sigma_threshold_bps: float = 0.85,
    scale_threshold_bps: float = 1.20,
) -> plt.Figure:
    """Plot real-time cycle detector, robust MAD Z-score signals with executed entries, and active DV01."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax_cyc, ax_z, ax_dv01) = plt.subplots(
        3,
        1,
        figsize=(14.8, 9.8),
        sharex=True,
        gridspec_kw={"height_ratios": [0.95, 1.35, 0.85]},
    )

    ref_key = "Classic PCA WFO" if "Classic PCA WFO" in wfo_results else next(iter(wfo_results))
    ref_res = wfo_results[ref_key]
    ref_sig = ref_res.signals_oos_df
    first_oos_dt = ref_sig.index.min()
    end_dt = ref_sig.index.max()

    for ax in (ax_cyc, ax_z, ax_dv01):
        _shade_regimes(ax, end_dt)

    # Panel A: Real-time causal market cycle detector (sigma_sizing & MAD scale)
    ax_cyc.plot(
        ref_sig.index,
        ref_sig["sigma_sizing_bps"],
        color="#1f77b4",
        linewidth=1.35,
        label=r"Sizing Vol $\max(\mathrm{EWMA}_{0.94}, \sigma_{63\mathrm{d}})$ (bps/day)",
    )
    ax_cyc.plot(
        ref_sig.index,
        ref_sig["scale_z_bps"],
        color="#d35400",
        linewidth=1.1,
        alpha=0.85,
        label=r"126d Spread Dispersion $s_t^{\mathrm{MAD}}$ (bps)",
    )
    ax_cyc.axhline(
        sigma_threshold_bps,
        color="#1f77b4",
        linestyle="--",
        linewidth=0.95,
        alpha=0.75,
        label=f"Vol Guard Threshold ({sigma_threshold_bps:.2f} bps/day)",
    )
    ax_cyc.axhline(
        scale_threshold_bps,
        color="#d35400",
        linestyle=":",
        linewidth=1.0,
        alpha=0.75,
        label=f"MAD Guard Threshold ({scale_threshold_bps:.2f} bps)",
    )
    if "rt_cycle_alive" in ref_sig.columns:
        alive_mask = ref_sig["rt_cycle_alive"].astype(bool)
        ax_cyc.fill_between(
            ref_sig.index,
            0.0,
            float(max(ref_sig["scale_z_bps"].max(), ref_sig["sigma_sizing_bps"].max())) * 1.02,
            where=alive_mask,
            color="#2ecc71",
            alpha=0.10,
            label="Real-Time Cycle Alive (Guard Gate Open)",
        )
    ax_cyc.set_title(
        f"Real-Time Causal Cycle Detector ({ref_key}): Detecting Monetary Transitions Without 4-Year Lag",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_cyc.set_ylabel("Volatility / Scale (bps)")
    ax_cyc.set_ylim(0.0, min(float(ref_sig["scale_z_bps"].quantile(0.995)) * 1.25, 8.0))
    ax_cyc.legend(loc="upper right", ncol=2, fontsize=8.0)

    # Panel B: Robust MAD Z-Score, annual stepped effective thresholds, and executed entries
    for m_key in ("Classic PCA WFO", "ROBPCA WFO"):
        if m_key not in wfo_results:
            continue
        res = wfo_results[m_key]
        sig_m = res.signals_oos_df
        col = MODEL_COLORS.get(m_key, "#2c3e50")
        alpha_line = 0.80 if m_key == ref_key else 0.50
        ax_z.plot(
            sig_m.index,
            sig_m["z_score"],
            color=col,
            linewidth=0.95,
            alpha=alpha_line,
            label=f"{m_key} Robust MAD Z-Score",
        )
        trades = res.oos_backtest.trades_df
        if not trades.empty:
            sig_dts = pd.to_datetime(trades["entry_signal_date"])
            long_m = trades["direction"] > 0
            short_m = trades["direction"] < 0
            if long_m.any():
                ax_z.scatter(
                    sig_dts[long_m],
                    trades.loc[long_m, "entry_z"],
                    color=col,
                    edgecolor="black",
                    linewidth=0.5,
                    marker="^",
                    s=54,
                    zorder=5,
                    label=f"{m_key} Long ({int(long_m.sum())})",
                )
            if short_m.any():
                ax_z.scatter(
                    sig_dts[short_m],
                    trades.loc[short_m, "entry_z"],
                    color=col,
                    edgecolor="black",
                    linewidth=0.5,
                    marker="v",
                    s=54,
                    zorder=5,
                    label=f"{m_key} Short ({int(short_m.sum())})",
                )

    ax_z.step(
        ref_sig.index,
        ref_sig["wfo_entry_z"],
        where="post",
        color="#2c3e50",
        linestyle="--",
        linewidth=1.1,
        alpha=0.85,
        label=f"{ref_key} Annual Entry Band (±z_eff)",
    )
    ax_z.step(
        ref_sig.index,
        -ref_sig["wfo_entry_z"],
        where="post",
        color="#2c3e50",
        linestyle="--",
        linewidth=1.1,
        alpha=0.85,
    )
    ax_z.axhline(0.0, color="black", linewidth=0.7, alpha=0.5)
    ax_z.set_ylim(-5.5, 5.5)
    ax_z.set_title(
        "Out-of-Sample Robust MAD Z-Score, Annual Stepped Thresholds, and Executed Butterfly Entries (2010–2026)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_z.set_ylabel("MAD Z-Score")
    ax_z.legend(loc="upper right", ncol=4, fontsize=7.9)

    # Panel C: Active belly risk allocation (|DV01_5Y|)
    for m_name, res in wfo_results.items():
        d_df = res.oos_backtest.daily_df
        col = MODEL_COLORS.get(m_name, "#2c3e50")
        ls = "--" if "Naive" in m_name else "-"
        n_tr = int(len(res.oos_backtest.trades_df))
        ax_dv01.plot(
            d_df.index,
            d_df["dv01_5Y"].abs(),
            color=col,
            linestyle=ls,
            linewidth=1.15,
            alpha=0.85,
            label=f"{m_name} ({n_tr} trades)",
        )
    ax_dv01.set_title("Active 5Y Belly Risk Allocation in Portfolio (|DV01_5Y|, EUR/bp)", fontsize=11.2, fontweight="bold")
    ax_dv01.set_ylabel("EUR / bp")
    ax_dv01.set_xlim(first_oos_dt, end_dt)
    ax_dv01.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_dv01.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_dv01.legend(loc="upper left", ncol=3, fontsize=8.5)

    plt.tight_layout()
    return fig


def plot_walk_forward_results(
    v1_reference: BacktestResult | None,
    wfo_results: dict[str, WalkForwardResult],
    wfo_cost_sens_df: pd.DataFrame | None = None,
    wfo_breakeven: pd.Series | None = None,
    base_half_spread: float = 0.15,
    include_cost_panel: bool = True,
) -> plt.Figure:
    """Plot 100% OOS Walk-Forward equity curves, drawdown, annual parameter heatmap, and optional cost sensitivity."""
    from matplotlib.patches import Rectangle

    sns.set_theme(style="whitegrid", context="notebook")
    first_oos_dt = min(res.oos_backtest.daily_df.index.min() for res in wfo_results.values())
    end_dt = max(res.oos_backtest.daily_df.index.max() for res in wfo_results.values())

    show_cost = bool(include_cost_panel and wfo_cost_sens_df is not None and wfo_breakeven is not None)
    if v1_reference is None and not show_cost:
        fig = plt.figure(figsize=(14.8, 10.6))
        gs = fig.add_gridspec(3, 1, height_ratios=[1.20, 0.72, 1.05], hspace=0.38)
        ax_eq = fig.add_subplot(gs[0, 0])
        ax_dd = fig.add_subplot(gs[1, 0], sharex=ax_eq)
        ax_heat = fig.add_subplot(gs[2, 0])
        ax_cost = None
        _shade_regimes(ax_eq, end_dt)
        _shade_regimes(ax_dd, end_dt)
    elif v1_reference is None:
        fig = plt.figure(figsize=(15.0, 11.4))
        gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 0.72, 1.0], width_ratios=[1.35, 1.0], hspace=0.38, wspace=0.24)
        ax_eq = fig.add_subplot(gs[0, :])
        ax_dd = fig.add_subplot(gs[1, :], sharex=ax_eq)
        ax_heat = fig.add_subplot(gs[2, 0])
        ax_cost = fig.add_subplot(gs[2, 1])
        _shade_regimes(ax_eq, end_dt)
        _shade_regimes(ax_dd, end_dt)
    else:
        fig = plt.figure(figsize=(15.0, 9.8))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], width_ratios=[1.35, 1.0], hspace=0.36, wspace=0.24)
        ax_eq = fig.add_subplot(gs[0, :])
        ax_dd = None
        ax_heat = fig.add_subplot(gs[1, 0])
        ax_cost = fig.add_subplot(gs[1, 1]) if show_cost else None
        _shade_regimes(ax_eq, end_dt)

        df_v1 = v1_reference.daily_df.loc[first_oos_dt:]
        v1_rebased_pct = 100.0 * (df_v1["cum_net_pnl"] - df_v1["cum_net_pnl"].iloc[0]) / v1_reference.initial_capital
        ax_eq.plot(
            df_v1.index,
            v1_rebased_pct,
            color="#95a5a6",
            linestyle=":",
            linewidth=1.5,
            label=f"{v1_reference.model_name} (V1 Rebased {first_oos_dt.year}–{end_dt.year})",
        )

    for model_name, res in wfo_results.items():
        df = res.oos_backtest.daily_df
        color = MODEL_COLORS.get(model_name, "#2c3e50")
        ls = "--" if "Naive" in model_name else "-"
        lw = 2.2 if "PCA" in model_name else 1.5
        ret_pct = 100.0 * df["cum_net_pnl"] / res.oos_backtest.initial_capital
        ax_eq.plot(df.index, ret_pct, label=model_name, color=color, linestyle=ls, linewidth=lw)
        if ax_dd is not None:
            ax_dd.plot(df.index, df["drawdown_pct"], label=model_name, color=color, linestyle=ls, linewidth=1.4)

    ax_eq.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
    ax_eq.set_xlim(first_oos_dt, end_dt)
    ax_eq.set_title(
        f"Cycle-Adaptive Rolling Walk-Forward (4Y Train -> 1Y OOS): 100% Out-of-Sample Net Return ({first_oos_dt.year}–{end_dt.year}, c = {base_half_spread:.2f} bps)",
        fontsize=11.8,
        fontweight="bold",
    )
    ax_eq.set_ylabel("Net Excess Return (%)")
    ax_eq.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_eq.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_eq.legend(loc="upper left", ncol=3, fontsize=8.8)

    if ax_dd is not None:
        ax_dd.axhline(0.0, color="black", linewidth=0.7, alpha=0.5)
        ax_dd.set_xlim(first_oos_dt, end_dt)
        ax_dd.set_title("100% Out-of-Sample Underwater Drawdown (%)", fontsize=11.0, fontweight="bold")
        ax_dd.set_ylabel("Drawdown (%)")
        ax_dd.xaxis.set_major_locator(mdates.YearLocator(2))
        ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Annual Walk-Forward Regime Activation & Selected (entry_z / hurdle_eta) + OOS Trades Heatmap.
    model_names = list(wfo_results.keys())
    years = list(next(iter(wfo_results.values())).fold_schedule_df.index)
    heat_vals = np.zeros((len(model_names), len(years)), dtype=float)
    annot_mat = np.empty((len(model_names), len(years)), dtype=object)
    guarded_coords: list[tuple[int, int]] = []

    for r_idx, m_name in enumerate(model_names):
        f_df = wfo_results[m_name].fold_schedule_df
        for c_idx, yr in enumerate(years):
            row = f_df.loc[yr]
            if bool(row["Active"]):
                eta = float(row["Selected_Hurdle_Mult"])
                z_e = float(row["Selected_Entry_Z"])
                n_tr = int(row.get("OOS_Trades", 0))
                mode_lbl = str(row.get("Regime_Mode", "Normal"))
                heat_vals[r_idx, c_idx] = eta
                star = "*" if mode_lbl == "Guarded" else ""
                annot_mat[r_idx, c_idx] = f"{z_e:.2g}/{int(eta)}x{star}\n({n_tr})"
                if mode_lbl == "Guarded":
                    guarded_coords.append((c_idx, r_idx))
            else:
                heat_vals[r_idx, c_idx] = 0.0
                annot_mat[r_idx, c_idx] = "CASH"

    x_lbls = [str(y) if not show_cost else str(y)[2:] for y in years]
    sns.heatmap(
        heat_vals,
        ax=ax_heat,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=9.0,
        annot=annot_mat,
        fmt="",
        annot_kws={"size": 8.0 if not show_cost else 7.2},
        cbar_kws={"label": "Effective Cost Hurdle η"},
        xticklabels=x_lbls,
        yticklabels=model_names,
        linewidths=0.6,
        linecolor="#ecf0f1",
    )
    for c_idx, r_idx in guarded_coords:
        ax_heat.add_patch(
            Rectangle(
                (c_idx + 0.04, r_idx + 0.04),
                0.92,
                0.92,
                fill=False,
                edgecolor="#e67e22",
                linestyle="--",
                linewidth=1.4,
            )
        )
    ax_heat.set_title(
        "Annual WFO Schedule: $z_{\\mathrm{eff}} / \\eta_{\\mathrm{eff}}$ & (OOS Trades)  |  Dashed Orange (*) = Guarded Real-Time Cycle Mode",
        fontsize=10.8,
        fontweight="bold",
    )
    ax_heat.set_xlabel("Out-of-Sample Test Year")

    # Optional Cost sensitivity panel (when not plotted separately in Figure 7.4).
    if ax_cost is not None and wfo_cost_sens_df is not None and wfo_breakeven is not None:
        for model_name, grp in wfo_cost_sens_df.groupby("Model", sort=False):
            color = MODEL_COLORS.get(model_name, "#2c3e50")
            ls = "--" if "Naive" in model_name else "-"
            c_star = wfo_breakeven.get(model_name, np.nan)
            lbl = f"{model_name} (c*={c_star:.2f} bps)" if np.isfinite(c_star) else model_name
            ax_cost.plot(
                grp["Half_Spread_bps"],
                grp["Sharpe_Ratio"],
                marker="o",
                markersize=4.5,
                linewidth=1.9,
                linestyle=ls,
                color=color,
                label=lbl,
            )
        ax_cost.axhline(0.0, color="black", linewidth=0.9)
        ax_cost.axvline(
            base_half_spread,
            color="#7f8c8d",
            linestyle="--",
            linewidth=1.2,
            label=f"Market Half-Spread ({base_half_spread:.2f} bps)",
        )
        ax_cost.set_xlabel("Half-Spread Cost per Leg $c$ (bps of DV01)")
        ax_cost.set_ylabel("100% OOS Net Excess Sharpe Ratio")
        ax_cost.set_title("WFO Cost Sensitivity & Breakeven Half-Spread $c^*$", fontsize=11.0, fontweight="bold")
        ax_cost.legend(loc="upper right", fontsize=8.4)

    return fig
