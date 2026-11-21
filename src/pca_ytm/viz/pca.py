"""Visualizations for yield curve PCA eigenvalues, loadings, scores, and reconstruction errors."""

from matplotlib.lines import Line2D
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
import seaborn as sns

from pca_ytm.pca.decomposition import PCAResult, reconstruct_from_pca
from pca_ytm.utils.config import load_config
from pca_ytm.viz.curves import _shade_regimes

REGIME_COLORS = ["#2c3e50", "#1f77b4", "#8e44ad", "#d35400"]


def plot_correlation_overview_and_decay(
    regimes_changes: dict[str, pd.DataFrame],
    full_key: str = "Full Sample (2004-Present)",
) -> plt.Figure:
    """Plot the full-sample correlation matrix alongside regime correlation decay curves."""
    if full_key not in regimes_changes:
        full_key = next(iter(regimes_changes))
    df_full = regimes_changes[full_key]
    cols = list(df_full.columns)
    x_pos = np.arange(len(cols))

    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14.6, 5.4),
        gridspec_kw={"width_ratios": [1.05, 1.25]},
    )

    # Panel 1: Single full-sample correlation heatmap.
    corr_full = df_full.corr()
    sns.heatmap(
        corr_full,
        ax=axes[0],
        vmin=0.2,
        vmax=1.0,
        cmap="YlGnBu",
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.8},
        square=True,
        cbar=True,
        cbar_kws={"shrink": 0.88},
    )
    axes[0].set_title(
        f"Full Sample Correlation Matrix (n={len(df_full)})",
        fontsize=11.8,
        fontweight="bold",
    )
    axes[0].set_xlabel("")
    axes[0].set_ylabel("")

    # Panel 2: Correlation decay from 2Y and 10Y anchors across regimes.
    anchor_2y = "2Y" if "2Y" in cols else cols[min(3, len(cols) - 1)]
    anchor_10y = "10Y" if "10Y" in cols else cols[-min(4, len(cols))]
    ax1 = axes[1]

    for idx, (label, df_reg) in enumerate(regimes_changes.items()):
        corr_reg = df_reg[cols].corr()
        color = REGIME_COLORS[idx % len(REGIME_COLORS)]
        is_full = label == full_key

        ax1.plot(
            x_pos,
            corr_reg[anchor_2y].values,
            color=color,
            linestyle="-",
            marker="o",
            markersize=4.2,
            linewidth=2.1 if not is_full else 1.8,
            alpha=0.95 if not is_full else 0.85,
            label=f"{label} (vs. {anchor_2y})",
        )
        ax1.plot(
            x_pos,
            corr_reg[anchor_10y].values,
            color=color,
            linestyle="--",
            marker="s",
            markersize=4.0,
            linewidth=1.6,
            alpha=0.85,
        )

    ax1.axhline(0.0, color="#7f8c8d", linestyle=":", linewidth=0.9)
    ax1.set_ylim(-0.05, 1.08)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(cols, rotation=45, ha="right")
    ax1.set_xlabel("Maturity")
    ax1.set_ylabel("Pairwise Correlation")
    ax1.set_title(
        f"Correlation Decay by Regime: Anchor {anchor_2y} vs. Anchor {anchor_10y}",
        fontsize=11.8,
        fontweight="bold",
    )

    handles, labels = ax1.get_legend_handles_labels()
    anchor_proxies = [
        Line2D([0], [0], color="#444444", linestyle="-", marker="o", markersize=4.5, lw=1.8, label=f"Solid: corr with {anchor_2y}"),
        Line2D([0], [0], color="#444444", linestyle="--", marker="s", markersize=4.2, lw=1.6, label=f"Dashed: corr with {anchor_10y}"),
    ]
    ax1.legend(
        handles + anchor_proxies,
        labels + [p.get_label() for p in anchor_proxies],
        loc="lower right",
        ncol=2,
        frameon=True,
        fontsize=8.2,
    )

    fig.tight_layout()
    return fig


def plot_correlation_matrix_by_regime(
    regimes_data: dict[str, pd.DataFrame],
    title: str = "Daily Yield Changes Correlation Matrix by Regime",
) -> plt.Figure:
    """Plot a 2x2 grid of correlation heatmaps across the full sample and each study regime."""
    items = list(regimes_data.items())[:4]
    sns.set_theme(style="white", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    axes_flat = axes.ravel()

    for ax, (label, df_reg) in zip(axes_flat, items):
        corr = df_reg.corr()
        sns.heatmap(
            corr,
            ax=ax,
            vmin=0.0,
            vmax=1.0,
            cmap="YlGnBu",
            annot=True,
            fmt=".2f",
            annot_kws={"size": 8},
            square=True,
            cbar=True,
        )
        ax.set_title(f"{label} (n={len(df_reg)})", fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")

    for idx in range(len(items), 4):
        axes_flat[idx].axis("off")

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig


def plot_scree_and_cumulative_variance(
    regime_results: dict[str, PCAResult],
    title_suffix: str = "",
) -> plt.Figure:
    """Plot explained variance bars (PC1-PC4) and cumulative variance curves (PC1-PC6)."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    items = list(regime_results.items())
    n_regimes = len(items)
    pcs_bar = [f"PC{i}" for i in range(1, 5)]
    x = np.arange(len(pcs_bar))
    width = 0.8 / max(n_regimes, 1)

    for idx, (label, res) in enumerate(items):
        color = REGIME_COLORS[idx % len(REGIME_COLORS)]
        vals = [100.0 * float(res.explained_variance_ratio.get(pc, 0.0)) for pc in pcs_bar]
        offset = (idx - (n_regimes - 1) / 2.0) * width
        axes[0].bar(x + offset, vals, width=width, label=label, color=color, alpha=0.88)

        max_k = min(6, len(res.cumulative_variance_ratio))
        ks = np.arange(1, max_k + 1)
        cum_vals = 100.0 * res.cumulative_variance_ratio.iloc[:max_k].to_numpy()
        ls = "--" if idx == 0 else "-"
        axes[1].plot(
            ks,
            cum_vals,
            marker="o",
            markersize=5,
            linewidth=2.0,
            linestyle=ls,
            color=color,
            label=label,
        )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(pcs_bar)
    axes[0].set_ylabel("Explained Variance (%)")
    axes[0].set_title(f"Explained Variance by Component{title_suffix}", fontsize=12, fontweight="bold")
    axes[0].legend(frameon=True)

    axes[1].axhline(95.0, color="#7f8c8d", linestyle=":", linewidth=1.0, label="95% threshold")
    axes[1].axhline(99.0, color="#95a5a6", linestyle="-.", linewidth=1.0, label="99% threshold")
    axes[1].set_xticks(np.arange(1, 7))
    axes[1].set_ylim(50.0, 101.0)
    axes[1].set_xlabel("Number of Principal Components")
    axes[1].set_ylabel("Cumulative Explained Variance (%)")
    axes[1].set_title(f"Cumulative Explained Variance{title_suffix}", fontsize=12, fontweight="bold")
    axes[1].legend(frameon=True)

    fig.tight_layout()
    return fig


def plot_loadings_comparison(
    regime_results: dict[str, PCAResult],
    title_suffix: str = "",
) -> plt.Figure:
    """Plot PC1 (Level), PC2 (Slope), and PC3 (Curvature) loadings across discrete maturities."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.0), sharey=True)

    pc_titles = [
        ("PC1", "PC1: Level\n" + r"(0 sign changes $\leftrightarrow$ NSS $\beta_0$)"),
        ("PC2", "PC2: Slope\n" + r"(1 sign change $\leftrightarrow$ NSS $\beta_1$)"),
        ("PC3", "PC3: Curvature\n" + r"(2 sign changes $\leftrightarrow$ NSS $\beta_2/\beta_3$)"),
    ]
    items = list(regime_results.items())

    for ax, (pc, subtitle) in zip(axes, pc_titles):
        cols_ref: list[str] = []
        for idx, (label, res) in enumerate(items):
            if pc not in res.loadings.columns:
                continue
            cols = list(res.tenors)
            cols_ref = cols
            x_pos = np.arange(len(cols))
            ls = "--" if idx == 0 else "-"
            lw = 2.2 if idx == 0 else 1.8
            color = REGIME_COLORS[idx % len(REGIME_COLORS)]
            ax.plot(
                x_pos,
                res.loadings.loc[cols, pc].values,
                marker="o",
                markersize=4.6,
                linewidth=lw,
                linestyle=ls,
                color=color,
                label=label,
            )

        ax.axhline(0.0, color="#2c3e50", linestyle="--", linewidth=1.1, alpha=0.85)
        ax.set_title(subtitle, fontsize=11.2, fontweight="bold")
        ax.set_xlabel("Maturity")
        if cols_ref:
            ax.set_xticks(np.arange(len(cols_ref)))
            ax.set_xticklabels(cols_ref, rotation=45, ha="right")

    y_min, y_max = axes[0].get_ylim()
    pad = 0.08 * (y_max - y_min)
    axes[0].set_ylim(y_min - pad, y_max + pad)
    axes[0].set_ylabel("Eigenvector Loading")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=len(labels),
        frameon=True,
        fontsize=9.2,
    )
    fig.suptitle(
        f"PCA Factor Loadings Across Regimes{title_suffix}",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.85])
    return fig


def plot_factor_scores_history(
    result: PCAResult,
    cumulative: bool = False,
) -> plt.Figure:
    """Plot PC1, PC2, and PC3 factor score time series (or cumulative sums) with regimes."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(3, 1, figsize=(13, 8.2), sharex=True)

    pcs = [("PC1", "PC1 (Level)", "#1f77b4"), ("PC2", "PC2 (Slope)", "#8e44ad"), ("PC3", "PC3 (Curvature)", "#d35400")]
    series_df = result.scores[["PC1", "PC2", "PC3"]].cumsum() if cumulative else result.scores[["PC1", "PC2", "PC3"]]
    mode_label = "Cumulative Factor Scores" if cumulative else "Factor Scores"

    for ax, (pc, label, color) in zip(axes, pcs):
        _shade_regimes(ax, series_df.index.max())
        ax.plot(series_df.index, series_df[pc], linewidth=1.1, color=color)
        ax.axhline(0.0, color="#2c3e50", linestyle=":", linewidth=0.9)
        ax.set_ylabel(label)

    axes[0].set_title(
        f"{result.name} — {mode_label} ({result.input_type.capitalize()}, {result.matrix_type.capitalize()})",
        fontsize=12,
        fontweight="bold",
    )
    axes[-1].set_xlabel("Date")
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    return fig


def plot_reconstruction_rmse_by_tenor(
    regimes_data: dict[str, pd.DataFrame],
    regime_results: dict[str, PCAResult],
    n_components: int = 3,
    unit_label: str = "bps",
) -> plt.Figure:
    """Plot k-component PCA reconstruction RMSE across discrete maturities for each regime."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(11.5, 4.8))

    cols_ref: list[str] = []
    for idx, (label, res) in enumerate(regime_results.items()):
        df_orig = regimes_data[label].loc[res.scores.index, res.tenors]
        recon = reconstruct_from_pca(res, n_components=n_components)
        rmse = np.sqrt(((df_orig - recon) ** 2).mean(axis=0))

        cols = list(res.tenors)
        cols_ref = cols
        x_pos = np.arange(len(cols))
        ls = "--" if idx == 0 else "-"
        color = REGIME_COLORS[idx % len(REGIME_COLORS)]
        ax.plot(
            x_pos,
            rmse.loc[cols].values,
            marker="o",
            markersize=5,
            linewidth=1.9,
            linestyle=ls,
            color=color,
            label=label,
        )

    if cols_ref:
        ax.set_xticks(np.arange(len(cols_ref)))
        ax.set_xticklabels(cols_ref)
    ax.set_title(f"{n_components}-Component PCA Reconstruction RMSE by Maturity", fontsize=12, fontweight="bold")
    ax.set_xlabel("Maturity")
    ax.set_ylabel(f"RMSE ({unit_label})")
    ax.legend(frameon=True)
    fig.tight_layout()
    return fig


def plot_classic_vs_robust_loadings(
    classic_results: dict[str, PCAResult],
    robust_results: dict[str, PCAResult],
    full_key: str = "Full Sample (2004-Present)",
    ex_stress_key: str = "Ex-Stress Benchmark",
    regime_dist_key: str = "2004-2011",
) -> plt.Figure:
    """Compare Full-Sample Classical, Robust, and Ex-Stress loadings plus wing distortions."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15.6, 7.6),
        sharex=True,
        sharey="row",
        gridspec_kw={"height_ratios": [1.45, 1.0]},
    )

    pc_titles = [
        ("PC1", "PC1: Level"),
        ("PC2", "PC2: Slope"),
        ("PC3", "PC3: Curvature"),
    ]
    c_full = classic_results[full_key]
    r_full = robust_results[full_key]
    c_ex = classic_results.get(ex_stress_key)
    cols = list(c_full.tenors)
    x_pos = np.arange(len(cols))

    # Top row: Classical Full vs. Robust Full vs. Ex-Stress Benchmark.
    for col_idx, (pc, subtitle) in enumerate(pc_titles):
        ax_top = axes[0, col_idx]
        ax_top.plot(
            x_pos,
            c_full.loadings.loc[cols, pc].values,
            color="#c0392b",
            linestyle="-",
            marker="o",
            markersize=4.5,
            linewidth=2.0,
            label="Classical PCA (Full Sample)",
        )
        ax_top.plot(
            x_pos,
            r_full.loadings.loc[cols, pc].values,
            color="#1f77b4",
            linestyle="-",
            marker="D",
            markersize=4.3,
            linewidth=2.0,
            label="ROBPCA (Full Sample, Hubert et al. 2005)",
        )
        if c_ex is not None:
            ax_top.plot(
                x_pos,
                c_ex.loadings.loc[cols, pc].values,
                color="#27ae60",
                linestyle="--",
                marker="^",
                markersize=4.5,
                linewidth=1.9,
                label="Classical PCA (Ex-Stress Benchmark)",
            )
        ax_top.axhline(0.0, color="#2c3e50", linestyle="--", linewidth=1.0, alpha=0.75)
        ax_top.set_title(subtitle, fontsize=11.5, fontweight="bold")

    y0_min, y0_max = axes[0, 0].get_ylim()
    pad0 = 0.08 * (y0_max - y0_min)
    axes[0, 0].set_ylim(y0_min - pad0, y0_max + pad0)
    axes[0, 0].set_ylabel("Eigenvector Loading")

    # Bottom row: Loading distortion (Classic - Robust) magnified via bar chart.
    bar_w = 0.38
    has_regime = regime_dist_key in classic_results and regime_dist_key in robust_results
    for col_idx, (pc, _) in enumerate(pc_titles):
        ax_bot = axes[1, col_idx]
        diff_full = c_full.loadings.loc[cols, pc].values - r_full.loadings.loc[cols, pc].values
        if has_regime:
            diff_reg = (
                classic_results[regime_dist_key].loadings.loc[cols, pc].values
                - robust_results[regime_dist_key].loadings.loc[cols, pc].values
            )
            ax_bot.bar(
                x_pos - bar_w / 2.0,
                diff_full,
                width=bar_w,
                color="#c0392b",
                alpha=0.82,
                label="Full Sample (Classic − Robust)",
            )
            ax_bot.bar(
                x_pos + bar_w / 2.0,
                diff_reg,
                width=bar_w,
                color="#2980b9",
                alpha=0.82,
                label=f"{regime_dist_key} (Classic − Robust)",
            )
        else:
            ax_bot.bar(
                x_pos,
                diff_full,
                width=0.6,
                color="#c0392b",
                alpha=0.82,
                label="Full Sample (Classic − Robust)",
            )

        ax_bot.axhline(0.0, color="#2c3e50", linestyle="-", linewidth=0.9)
        ax_bot.set_title(f"{pc} Outlier Distortion (Δv)", fontsize=10.5, fontweight="bold")
        ax_bot.set_xlabel("Maturity")
        ax_bot.set_xticks(x_pos)
        ax_bot.set_xticklabels(cols, rotation=45, ha="right")

    y1_min, y1_max = axes[1, 0].get_ylim()
    pad1 = 0.14 * max(y1_max - y1_min, 1e-4)
    axes[1, 0].set_ylim(y1_min - pad1, y1_max + pad1)
    axes[1, 0].set_ylabel("Loading Shift (Δv)")
    axes[1, 0].legend(loc="lower right", frameon=True, fontsize=8.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=len(labels),
        frameon=True,
        fontsize=9.0,
    )
    fig.suptitle(
        "Classical PCA vs. ROBPCA vs. Ex-Stress Benchmark: Loadings and Wing Distortions",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    return fig


def plot_robpca_outlier_map(outlier_map_df: pd.DataFrame) -> plt.Figure:
    """Plot the Hubert-Rousseeuw ROBPCA Diagnostic Outlier Map (SD vs. OD) and stress breakdown."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14.8, 5.5),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )

    sd = outlier_map_df["Score_Distance"]
    od = outlier_map_df["Orthogonal_Distance"]
    sd_cut = float(outlier_map_df["SD_Cutoff"].iloc[0])
    od_cut = float(outlier_map_df["OD_Cutoff"].iloc[0])

    # Left panel: Score Distance (SD) vs. Orthogonal Distance (OD) colored by stress window.
    ax0 = axes[0]
    window_styles = [
        ("Normal / Other", "#95a5a6", 10, 0.35, 1),
        ("Euro Sovereign Debt Crisis (2011-2012)", "#e67e22", 18, 0.72, 2),
        ("Inflation & Rate Hike Shock (2022-2023)", "#d35400", 18, 0.72, 3),
        ("COVID-19 Shock (2020)", "#8e44ad", 24, 0.85, 4),
        ("Global Financial Crisis (2008-2009)", "#c0392b", 24, 0.85, 5),
    ]
    short_win = {
        "Normal / Other": "Normal / Non-Stress",
        "Global Financial Crisis (2008-2009)": "GFC (2008–09)",
        "Euro Sovereign Debt Crisis (2011-2012)": "Euro Debt (2011–12)",
        "COVID-19 Shock (2020)": "COVID-19 (2020)",
        "Inflation & Rate Hike Shock (2022-2023)": "Inflation (2022–23)",
    }

    for win_name, color, size, alpha, z_ord in window_styles:
        mask = outlier_map_df["Stress_Window"] == win_name
        if not mask.any():
            continue
        ax0.scatter(
            sd[mask],
            od[mask],
            s=size,
            color=color,
            alpha=alpha,
            edgecolors="none",
            zorder=z_ord,
            label=f"{short_win[win_name]} (n={int(mask.sum())})",
        )

    ax0.axvline(sd_cut, color="#2c3e50", linestyle="--", linewidth=1.2, zorder=6)
    ax0.axhline(od_cut, color="#2c3e50", linestyle="--", linewidth=1.2, zorder=6)
    ax0.set_xscale("log")
    ax0.set_yscale("log")

    x_lo, x_hi = max(float(sd.min()) * 0.85, 0.08), float(sd.max()) * 1.65
    y_lo, y_hi = max(float(od.min()) * 0.85, 0.15), float(od.max()) * 1.75
    ax0.set_xlim(x_lo, x_hi)
    ax0.set_ylim(y_lo, y_hi)

    # Quadrant labels placed cleanly in the four corners.
    quad_style = {"fontsize": 8.3, "fontweight": "bold", "alpha": 0.9}
    ax0.text(x_lo * 1.12, y_lo * 1.15, "Regular", color="#34495e", ha="left", va="bottom", **quad_style)
    ax0.text(x_hi * 0.88, y_lo * 1.15, "Good Leverage\n(High SD, Low OD)", color="#1f77b4", ha="right", va="bottom", **quad_style)
    ax0.text(x_lo * 1.12, y_hi * 0.84, "Orthogonal Outliers\n(Low SD, High OD)", color="#8e44ad", ha="left", va="top", **quad_style)
    ax0.text(x_hi * 0.88, y_hi * 0.84, "Bad Leverage\n(High SD, High OD)", color="#c0392b", ha="right", va="top", **quad_style)

    # Annotate top Bad Leverage dates (highest combined normalized distance).
    bad_mask = outlier_map_df["Outlier_Class"] == "Bad Leverage"
    if bad_mask.any():
        score_rank = (sd / sd_cut) * (od / od_cut)
        top_bad: list[pd.Timestamp] = []
        for dt in score_rank[bad_mask].sort_values(ascending=False).index:
            if len(top_bad) >= 3:
                break
            if all(abs((dt - prev).days) >= 30 for prev in top_bad):
                top_bad.append(dt)
        for idx_b, dt in enumerate(top_bad):
            ax0.annotate(
                dt.strftime("%Y-%m-%d"),
                xy=(float(sd.loc[dt]), float(od.loc[dt])),
                xytext=(-56, -14 - 12 * idx_b) if idx_b == 0 else (-62, 6),
                textcoords="offset points",
                fontsize=7.8,
                color="#2c3e50",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#bdc3c7", "alpha": 0.9},
                arrowprops={"arrowstyle": "->", "color": "#7f8c8d", "lw": 0.8},
                zorder=7,
            )

    ax0.set_xlabel(f"Score Distance SD (log scale, cutoff = {sd_cut:.2f})")
    ax0.set_ylabel(f"Orthogonal Distance OD (bps, log scale, cutoff = {od_cut:.2f})")
    ax0.set_title("ROBPCA Diagnostic Outlier Map (Hubert–Rousseeuw)", fontsize=11.8, fontweight="bold")
    ax0.legend(loc="lower left", bbox_to_anchor=(0.0, 0.14), frameon=True, fontsize=7.9)

    # Right panel: Breakdown of ROBPCA outlier classes across stress windows (%).
    ax1 = axes[1]
    order_windows = [
        "Normal / Other",
        "Euro Sovereign Debt Crisis (2011-2012)",
        "Inflation & Rate Hike Shock (2022-2023)",
        "COVID-19 Shock (2020)",
        "Global Financial Crisis (2008-2009)",
    ]
    present_wins = [w for w in order_windows if (outlier_map_df["Stress_Window"] == w).any()]
    ctab = pd.crosstab(outlier_map_df["Stress_Window"], outlier_map_df["Outlier_Class"], normalize="index") * 100.0
    ctab = ctab.reindex(present_wins).fillna(0.0)

    class_specs = [
        ("Good Leverage", "#1f77b4"),
        ("Orthogonal Outlier", "#8e44ad"),
        ("Bad Leverage", "#c0392b"),
    ]
    y_pos = np.arange(len(present_wins))
    left_accum = np.zeros(len(present_wins))
    for cls_name, color in class_specs:
        vals = ctab[cls_name].to_numpy() if cls_name in ctab.columns else np.zeros(len(present_wins))
        ax1.barh(
            y_pos,
            vals,
            left=left_accum,
            height=0.58,
            color=color,
            alpha=0.86,
            label=cls_name,
        )
        left_accum += vals

    for idx_y, total_pct in enumerate(left_accum):
        reg_pct = float(ctab["Regular"].iloc[idx_y]) if "Regular" in ctab.columns else 100.0 - total_pct
        ax1.text(
            total_pct + 1.2,
            y_pos[idx_y],
            f"{total_pct:.1f}% anomalous ({reg_pct:.1f}% regular)",
            va="center",
            ha="left",
            fontsize=8.2,
            color="#2c3e50",
        )

    ax1.set_xlim(0.0, max(float(left_accum.max()) * 1.48, 35.0))
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([short_win[w] for w in present_wins], fontsize=9.2)
    ax1.set_xlabel("Share of Trading Days (%)")
    ax1.set_title("Outlier Classification by Financial Stress Window", fontsize=11.8, fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.4)

    fig.tight_layout()
    return fig


def plot_rolling_pca_stability(rolling_df: pd.DataFrame) -> plt.Figure:
    """Compare 252-day rolling Classical vs. Robust PCA stability across stress periods."""
    cfg = load_config("data.yaml")
    stress_cfg = cfg.get("stress_periods", {})
    short_tags = {
        "gfc_2008": ("GFC\n2008–09", "#e74c3c"),
        "sovereign_debt": ("Euro Debt\n2011–12", "#e67e22"),
        "covid_19": ("COVID\n2020", "#8e44ad"),
        "inflation_shock": ("Inflation\n2022–23", "#d35400"),
    }

    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 1, figsize=(13.8, 7.6), sharex=True)

    blended_top = mtransforms.blended_transform_factory(axes[0].transData, axes[0].transAxes)
    for key, spec in stress_cfg.items():
        start_dt = pd.Timestamp(spec["start"])
        end_dt = pd.Timestamp(spec["end"])
        tag, color = short_tags.get(key, (spec.get("label", key), "#95a5a6"))
        for ax in axes:
            ax.axvspan(start_dt, end_dt, color=color, alpha=0.14, zorder=0)
        mid_dt = start_dt + (end_dt - start_dt) / 2
        axes[0].text(
            mid_dt,
            0.97,
            tag,
            transform=blended_top,
            ha="center",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            color="#2c3e50",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": color, "alpha": 0.9},
        )

    # Top panel: Rolling explained variance (%) — Classical vs. ROBPCA.
    axes[0].plot(
        rolling_df.index,
        rolling_df["Robust_Cum3_Var(%)"],
        color="#2c3e50",
        lw=1.9,
        label="ROBPCA Rolling Cum PC1–PC3 (%)",
    )
    axes[0].plot(
        rolling_df.index,
        rolling_df["Classic_Cum3_Var(%)"],
        color="#e67e22",
        lw=1.5,
        linestyle="--",
        label="Classical Rolling Cum PC1–PC3 (%)",
    )
    axes[0].plot(
        rolling_df.index,
        rolling_df["Robust_PC1_Var(%)"],
        color="#1f77b4",
        lw=1.8,
        label="ROBPCA Rolling PC1 (%)",
    )
    axes[0].plot(
        rolling_df.index,
        rolling_df["Classic_PC1_Var(%)"],
        color="#c0392b",
        lw=1.5,
        linestyle="--",
        label="Classical Rolling PC1 (%)",
    )
    axes[0].set_ylim(45.0, 108.0)
    axes[0].set_ylabel("Explained Variance (%)")
    axes[0].set_title(
        "252-Day Rolling Explained Variance: Classical PCA vs. ROBPCA",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].legend(loc="lower right", ncol=2, frameon=True, fontsize=8.5)

    # Bottom panel: Rolling loading stability (Mean Cos3 and Cos PC3) — Classical vs. ROBPCA.
    axes[1].plot(
        rolling_df.index,
        rolling_df["Robust_Mean_Cos3"],
        color="#1f77b4",
        lw=1.9,
        label="ROBPCA Mean Cos(PC1–PC3)",
    )
    axes[1].plot(
        rolling_df.index,
        rolling_df["Classic_Mean_Cos3"],
        color="#c0392b",
        lw=1.6,
        linestyle="--",
        label="Classical Mean Cos(PC1–PC3)",
    )
    axes[1].plot(
        rolling_df.index,
        rolling_df["Robust_Cos_PC3"],
        color="#16a085",
        lw=1.4,
        alpha=0.88,
        label="ROBPCA Cos(PC3 Curvature)",
    )
    axes[1].plot(
        rolling_df.index,
        rolling_df["Classic_Cos_PC3"],
        color="#e67e22",
        lw=1.4,
        linestyle=":",
        alpha=0.92,
        label="Classical Cos(PC3 Curvature)",
    )
    axes[1].axhline(0.90, color="#7f8c8d", linestyle=":", linewidth=1.0, label="0.90 stability threshold")

    min_cos = float(
        rolling_df[
            ["Robust_Mean_Cos3", "Classic_Mean_Cos3", "Robust_Cos_PC3", "Classic_Cos_PC3"]
        ].min().min()
    )
    axes[1].set_ylim(max(0.0, min_cos - 0.10), 1.05)
    axes[1].set_ylabel("Cosine Similarity vs. ROBPCA Reference")
    axes[1].set_xlabel("Rolling Window End Date")
    axes[1].set_title(
        "252-Day Rolling Factor Stability: Classical PCA vs. ROBPCA",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[1].legend(loc="lower right", ncol=2, frameon=True, fontsize=8.4)

    fig.tight_layout()
    return fig


def plot_stress_periods_comparison(stress_summary: pd.DataFrame) -> plt.Figure:
    """Compare in-stress Classical vs. Robust PCA stability and variance across crises."""
    short_names = {
        "Global Financial Crisis (2008-2009)": "GFC\n2008–09",
        "Euro Sovereign Debt Crisis (2011-2012)": "Euro Debt\n2011–12",
        "COVID-19 Shock (2020)": "COVID-19\n2020",
        "Inflation & Rate Hike Shock (2022-2023)": "Inflation\n2022–23",
    }
    labels = [short_names.get(idx, idx) for idx in stress_summary.index]
    x = np.arange(len(labels))
    width = 0.19

    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.4))

    # Left panel: Loading stability inside each crisis (Classical PCA vs. ROBPCA).
    stab_specs = [
        ("Classic_Mean_Cos3", "Classic Mean Cos(PC1–3)", "#c0392b"),
        ("Robust_Mean_Cos3", "ROBPCA Mean Cos(PC1–3)", "#1f77b4"),
        ("Classic_Krzanowski_S", "Classic Krzanowski S", "#e67e22"),
        ("Robust_Krzanowski_S", "ROBPCA Krzanowski S", "#27ae60"),
    ]
    for k_idx, (col, lbl, color) in enumerate(stab_specs):
        offset = (k_idx - 1.5) * width
        vals = stress_summary[col].values
        bars = axes[0].bar(x + offset, vals, width=width, label=lbl, color=color, alpha=0.88)
        for bar, val in zip(bars, vals):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.018,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )

    axes[0].axhline(0.90, color="#7f8c8d", linestyle=":", linewidth=1.0)
    axes[0].set_ylim(0.0, 1.24)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Subspace Alignment vs. ROBPCA Reference")
    axes[0].set_title(
        "In-Crisis Factor Stability: Classical PCA vs. ROBPCA",
        fontsize=11.8,
        fontweight="bold",
    )
    axes[0].legend(loc="upper center", ncol=2, frameon=True, fontsize=8.3)

    # Right panel: Variance concentration (PC1 and Cum 3PC) — Classical vs. ROBPCA.
    var_specs = [
        ("Classic_PC1_Var(%)", "Classic PC1 (%)", "#c0392b"),
        ("Robust_PC1_Var(%)", "ROBPCA PC1 (%)", "#1f77b4"),
        ("Classic_Cum3_Var(%)", "Classic Cum PC1–3 (%)", "#e67e22"),
        ("Robust_Cum3_Var(%)", "ROBPCA Cum PC1–3 (%)", "#27ae60"),
    ]
    for k_idx, (col, lbl, color) in enumerate(var_specs):
        offset = (k_idx - 1.5) * width
        vals = stress_summary[col].values
        bars = axes[1].bar(x + offset, vals, width=width, label=lbl, color=color, alpha=0.88)
        for bar, val in zip(bars, vals):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.4,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.4,
            )

    for i, (_, row) in enumerate(stress_summary.iterrows()):
        top_bar = max(float(row["Classic_Cum3_Var(%)"]), float(row["Robust_Cum3_Var(%)"]))
        axes[1].text(
            x[i],
            top_bar + 7.5,
            f"Var: {row['Total_Var_Classic_(bps2)']:.0f}→{row['Total_Var_Robust_(bps2)']:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#2c3e50",
        )

    axes[1].set_ylim(0.0, 130.0)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Explained Variance (%)")
    axes[1].set_title(
        "Variance Concentration & Total Variance (bps²): Classic → ROBPCA",
        fontsize=11.8,
        fontweight="bold",
    )
    axes[1].legend(loc="upper center", ncol=2, frameon=True, fontsize=8.3)

    fig.tight_layout()
    return fig
