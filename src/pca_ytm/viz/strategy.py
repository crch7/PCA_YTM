"""Visualizations for PCA-neutral butterfly hedging, OU signals, backtest equity, and PnL attribution."""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from pca_ytm.backtest.engine import BacktestResult
from pca_ytm.viz.curves import _shade_regimes

MODEL_COLORS = {
    "Naive": "#7f8c8d",
    "Classic PCA": "#1f77b4",
    "ROBPCA (No Veto)": "#8e44ad",
    "ROBPCA": "#d35400",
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
    ax_attr.set_title("Exact Repo-Financed PnL Attribution (2005–2026)", fontsize=11.5, fontweight="bold")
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
