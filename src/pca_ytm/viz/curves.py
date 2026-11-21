"""Publication-quality visualizations for European AAA yield curve analysis."""

from matplotlib.lines import Line2D
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
import seaborn as sns

from pca_ytm.curve.anomalies import compute_modified_zscores
from pca_ytm.curve.transformations import compute_curve_spreads, compute_yield_changes

REGIME_BOUNDARIES = [
    ("2004-09-06", "2011-12-31", "2004–2011", "#e8f1f8"),
    ("2012-01-01", "2021-12-31", "2012–2021", "#f4ecf7"),
    ("2021-01-01", None, "2021–Present", "#fef5e7"),
]


def _shade_regimes(ax: plt.Axes, end_date: pd.Timestamp) -> None:
    """Add subtle shaded spans and vertical separators for the three monetary regimes."""
    for idx, (start_str, end_str, label, color) in enumerate(REGIME_BOUNDARIES):
        start_dt = pd.Timestamp(start_str)
        end_dt = pd.Timestamp(end_str) if end_str is not None else end_date
        if idx == 2:
            # Avoid double-shading the 2021 overlap; draw boundary line at 2021-01-01
            ax.axvline(start_dt, color="#7f8c8d", linestyle="--", linewidth=1.0, alpha=0.8)
            ax.axvspan(pd.Timestamp("2022-01-01"), end_dt, color=color, alpha=0.35, zorder=0)
        else:
            ax.axvspan(start_dt, end_dt, color=color, alpha=0.35, zorder=0)
            if idx == 1:
                ax.axvline(start_dt, color="#7f8c8d", linestyle="--", linewidth=1.0, alpha=0.8)


def plot_yield_history_with_regimes(
    df_wide: pd.DataFrame,
    selected_tenors: list[str] | None = None,
) -> plt.Figure:
    """Plot historical ECB AAA spot yields across key maturities with regime stats."""
    tenors = selected_tenors or ["3M", "2Y", "5Y", "10Y", "30Y"]
    tenors = [t for t in tenors if t in df_wide.columns]

    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(13.5, 6.0))

    _shade_regimes(ax, df_wide.index.max())

    palette = sns.color_palette("viridis", n_colors=len(tenors))
    for color, tenor in zip(palette, tenors):
        series = df_wide[tenor].dropna()
        label = (
            f"{tenor} (μ={series.mean():.2f}%, "
            f"[{series.min():.2f}, {series.max():.2f}])"
        )
        ax.plot(df_wide.index, df_wide[tenor], label=label, linewidth=1.4, color=color)

    ax.axhline(0.0, color="#2c3e50", linestyle=":", linewidth=1.0, alpha=0.8)

    # Add headroom above data for non-overlapping regime summary boxes.
    y_min, y_max = ax.get_ylim()
    ax.set_ylim(y_min, y_max + 0.18 * (y_max - y_min))

    blended_x_data_y_axes = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    neg_ref_col = "2Y" if "2Y" in df_wide.columns else tenors[0]
    level_ref_col = "10Y" if "10Y" in df_wide.columns else tenors[-1]

    for idx, (start_str, end_str, label, _) in enumerate(REGIME_BOUNDARIES):
        start_dt = pd.Timestamp(start_str)
        end_dt = pd.Timestamp(end_str) if end_str is not None else df_wide.index.max()
        reg_slice = df_wide.loc[start_dt:end_dt]
        if reg_slice.empty:
            continue

        span_start = pd.Timestamp("2021-01-01") if idx == 2 else start_dt
        mid_dt = span_start + (end_dt - span_start) / 2
        mean_ref = float(reg_slice[level_ref_col].mean())
        neg_pct = 100.0 * float((reg_slice[neg_ref_col] < 0.0).mean())
        box_text = f"{label}\n{level_ref_col} μ={mean_ref:.2f}% | {neg_ref_col}<0: {neg_pct:.0f}%"
        ax.text(
            mid_dt,
            0.96,
            box_text,
            transform=blended_x_data_y_axes,
            ha="center",
            va="top",
            fontsize=8.6,
            fontweight="bold",
            color="#2c3e50",
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "white",
                "edgecolor": "#bdc3c7",
                "alpha": 0.9,
            },
            zorder=5,
        )

    ax.set_title(
        "ECB Euro Area AAA Spot Yield Curve Evolution (2004–Present)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_ylabel("Spot Yield (%)")
    ax.set_xlabel("Date")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(
        title="Maturity (Mean, [Min, Max])",
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        frameon=True,
        fontsize=8.8,
    )
    fig.tight_layout()
    return fig


def _plot_marginal_distribution(
    ax: plt.Axes,
    df_cols: list[tuple[str, pd.Series, str]],
    ylabel_unit: str,
) -> None:
    """Plot vertically aligned violin + boxplot summaries for spread/butterfly series."""
    data = [s.dropna().to_numpy() for _, s, _ in df_cols]
    positions = np.arange(1, len(df_cols) + 1)

    violins = ax.violinplot(
        data,
        positions=positions,
        widths=0.68,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body, (_, _, color) in zip(violins["bodies"], df_cols):
        body.set_facecolor(color)
        body.set_edgecolor("none")
        body.set_alpha(0.22)

    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.30,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#2c3e50", "linewidth": 1.8},
        whiskerprops={"color": "#5d6d7e", "linewidth": 1.1},
        capprops={"color": "#5d6d7e", "linewidth": 1.1},
    )
    for box, (_, _, color) in zip(bp["boxes"], df_cols):
        box.set_facecolor(color)
        box.set_alpha(0.65)
        box.set_edgecolor("#2c3e50")
        box.set_linewidth(1.0)

    ax.axhline(0.0, color="#2c3e50", linestyle=":", linewidth=0.9)
    ax.set_xticks(positions)
    ax.set_xticklabels([label for label, _, _ in df_cols], fontsize=9.0)
    ax.set_title(f"Distribution ({ylabel_unit})", fontsize=11.0, fontweight="bold")
    ax.tick_params(axis="y", labelleft=False)


def plot_regime_mean_curves(
    regimes_levels: dict[str, pd.DataFrame],
    regimes_changes: dict[str, pd.DataFrame] | None = None,
) -> plt.Figure:
    """Plot regime mean spot curves (with P25-P75 bands) and daily volatility profiles."""
    if regimes_changes is None:
        regimes_changes = {
            label: compute_yield_changes(df_lvl, scale_bps=True)
            for label, df_lvl in regimes_levels.items()
        }

    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.2), sharex=True)

    regime_styles = {
        "Full Sample (2004-Present)": ("#2c3e50", "--", "o"),
        "2004-2011": ("#1f77b4", "-", "o"),
        "2012-2021": ("#8e44ad", "-", "o"),
        "2021-Present": ("#d35400", "-", "o"),
    }
    fallback_colors = ["#16a085", "#c0392b", "#2980b9", "#7f8c8d"]

    first_df = next(iter(regimes_levels.values()))
    cols = list(first_df.columns)
    x_pos = np.arange(len(cols))

    for idx, (label, df_lvl) in enumerate(regimes_levels.items()):
        color, ls, marker = regime_styles.get(
            label, (fallback_colors[idx % len(fallback_colors)], "-", "o")
        )
        is_full_sample = "full" in label.lower()
        mean_curve = df_lvl[cols].mean()
        q25_curve = df_lvl[cols].quantile(0.25)
        q75_curve = df_lvl[cols].quantile(0.75)

        if "10Y" in cols and "2Y" in cols:
            mean_ref = float(df_lvl["10Y"].mean())
            slope_ref = float((df_lvl["10Y"] - df_lvl["2Y"]).mean() * 100.0)
            lbl_top = f"{label} (10Y μ={mean_ref:.2f}%, 10Y–2Y={slope_ref:+.0f} bps)"
        else:
            lbl_top = f"{label} (avg μ={float(mean_curve.mean()):.2f}%)"

        axes[0].plot(
            x_pos,
            mean_curve.values,
            marker=marker,
            markersize=4.8,
            linewidth=2.1 if not is_full_sample else 1.8,
            linestyle=ls,
            color=color,
            label=lbl_top,
            zorder=4 if not is_full_sample else 3,
        )
        if not is_full_sample:
            axes[0].fill_between(
                x_pos,
                q25_curve.values,
                q75_curve.values,
                color=color,
                alpha=0.14,
                zorder=1,
            )

        df_chg = regimes_changes[label][cols]
        vol_std = df_chg.std()
        vol_mad = 1.4826 * (df_chg - df_chg.median()).abs().median()
        lbl_bot = (
            f"{label} (avg Std={float(vol_std.mean()):.2f}, "
            f"max={float(vol_std.max()):.2f} bps)"
        )
        axes[1].plot(
            x_pos,
            vol_std.values,
            marker="s",
            markersize=4.8,
            linewidth=2.0 if not is_full_sample else 1.8,
            linestyle=ls,
            color=color,
            label=lbl_bot,
            zorder=4 if not is_full_sample else 3,
        )
        axes[1].plot(
            x_pos,
            vol_mad.values,
            linestyle=":",
            linewidth=1.5,
            color=color,
            alpha=0.85,
            zorder=3,
        )

    axes[0].axhline(0.0, color="#7f8c8d", linestyle=":", linewidth=0.9)
    y0_min, y0_max = axes[0].get_ylim()
    axes[0].set_ylim(y0_min, y0_max + 0.22 * (y0_max - y0_min))
    axes[0].set_title(
        "Mean Spot Yield Curve by Regime (Shaded Bands: P25–P75 Interquartile Range)",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_ylabel("Spot Yield (%)")
    axes[0].legend(loc="upper left", ncol=2, frameon=True, fontsize=8.4)

    y1_min, y1_max = axes[1].get_ylim()
    axes[1].set_ylim(y1_min, y1_max + 0.28 * (y1_max - y1_min))
    axes[1].set_title(
        "Daily Yield Change Volatility by Regime (Solid: Std vs. Dotted: Robust 1.4826·MAD)",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].set_xlabel("Maturity")
    axes[1].set_ylabel("Daily Volatility (bps)")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(cols)

    handles, labels = axes[1].get_legend_handles_labels()
    style_proxies = [
        Line2D([0], [0], color="#444444", linewidth=1.8, linestyle="-", marker="s", markersize=4.5, label="Classical Std(Δy)"),
        Line2D([0], [0], color="#444444", linewidth=1.6, linestyle=":", label="Robust 1.4826·MAD(Δy)"),
    ]
    axes[1].legend(
        handles + style_proxies,
        labels + [p.get_label() for p in style_proxies],
        loc="upper right",
        ncol=2,
        frameon=True,
        fontsize=8.3,
    )

    fig.tight_layout()
    return fig


def plot_spreads_and_butterflies(df_wide: pd.DataFrame) -> plt.Figure:
    """Plot slope and butterfly indicators with inversion shading and marginal distributions."""
    spreads = compute_curve_spreads(df_wide, scale_bps=True)

    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14.4, 7.4),
        sharey="row",
        gridspec_kw={"width_ratios": [4.2, 1.0]},
    )

    _shade_regimes(axes[0, 0], df_wide.index.max())
    _shade_regimes(axes[1, 0], df_wide.index.max())

    # Row 0: Slope indicators + marginal distributions.
    slope_specs = [
        ("Slope_10Y_3M", "10Y–3M", "#1f77b4"),
        ("Slope_10Y_2Y", "10Y–2Y", "#e67e22"),
    ]
    slope_dist_inputs: list[tuple[str, pd.Series, str]] = []
    for col, short_name, color in slope_specs:
        if col in spreads.columns:
            s = spreads[col]
            inv_pct = 100.0 * float((s < 0.0).mean())
            lbl = f"{short_name} (μ={s.mean():+.0f}±{s.std():.0f} bps, inv={inv_pct:.1f}%)"
            axes[0, 0].plot(spreads.index, s, label=lbl, linewidth=1.3, color=color)
            slope_dist_inputs.append((short_name, s, color))

    inv_col = "Slope_10Y_2Y" if "Slope_10Y_2Y" in spreads.columns else "Slope_10Y_3M"
    if inv_col in spreads.columns:
        axes[0, 0].fill_between(
            spreads.index,
            spreads[inv_col],
            0.0,
            where=spreads[inv_col] < 0.0,
            color="#e74c3c",
            alpha=0.18,
            label=f"{inv_col.replace('Slope_', '').replace('_', '–')} Inversion (<0 bps)",
        )

    axes[0, 0].axhline(0.0, color="#2c3e50", linestyle=":", linewidth=0.9)
    axes[0, 0].set_title("Yield Curve Slope Indicators (bps)", fontsize=12, fontweight="bold")
    axes[0, 0].set_ylabel("Spread (bps)")
    axes[0, 0].legend(loc="upper right", frameon=True, fontsize=8.6)
    axes[0, 0].tick_params(axis="x", labelbottom=False)

    if slope_dist_inputs:
        _plot_marginal_distribution(axes[0, 1], slope_dist_inputs, "bps")

    # Row 1: Butterfly curvature indicators + marginal distributions.
    fly_specs = [
        ("Butterfly_2Y_5Y_10Y", "2Y–5Y–10Y", "#27ae60"),
        ("Butterfly_2Y_10Y_30Y", "2Y–10Y–30Y", "#8e44ad"),
    ]
    fly_dist_inputs: list[tuple[str, pd.Series, str]] = []
    for col, short_name, color in fly_specs:
        if col in spreads.columns:
            s = spreads[col]
            q25, q75 = float(s.quantile(0.25)), float(s.quantile(0.75))
            lbl = f"{short_name} (μ={s.mean():+.0f}±{s.std():.0f} bps, IQR=[{q25:+.0f}, {q75:+.0f}])"
            axes[1, 0].plot(spreads.index, s, label=lbl, linewidth=1.3, color=color)
            fly_dist_inputs.append((short_name, s, color))

    axes[1, 0].axhline(0.0, color="#2c3e50", linestyle=":", linewidth=0.9)
    axes[1, 0].set_title("Yield Curve Curvature / Butterfly Indicators (bps)", fontsize=12, fontweight="bold")
    axes[1, 0].set_ylabel("Butterfly (bps)")
    axes[1, 0].set_xlabel("Date")
    axes[1, 0].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[1, 0].legend(loc="upper right", frameon=True, fontsize=8.6)

    if fly_dist_inputs:
        _plot_marginal_distribution(axes[1, 1], fly_dist_inputs, "bps")

    fig.tight_layout()
    return fig


def plot_yield_curve_heatmap(df_wide: pd.DataFrame) -> plt.Figure:
    """Plot a monthly-sampled term structure heatmap across maturities and time."""
    monthly = df_wide.resample("ME").mean()
    z = monthly.T.values

    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(13, 4.8))

    im = ax.imshow(
        z,
        aspect="auto",
        origin="lower",
        cmap="RdYlBu_r",
        interpolation="nearest",
    )

    ax.set_yticks(np.arange(len(monthly.columns)))
    ax.set_yticklabels(monthly.columns)

    year_positions = []
    year_labels = []
    seen_years: set[int] = set()
    for pos, dt in enumerate(monthly.index):
        if dt.year % 2 == 0 and dt.year not in seen_years:
            seen_years.add(dt.year)
            year_positions.append(pos)
            year_labels.append(str(dt.year))

    ax.set_xticks(year_positions)
    ax.set_xticklabels(year_labels)
    ax.set_title("ECB Euro Area AAA Spot Yield Curve Term Structure Heatmap (Monthly Average)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Maturity")

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Spot Yield (%)")
    fig.tight_layout()
    return fig


def plot_anomaly_overview(
    df_changes: pd.DataFrame,
    mahalanobis_df: pd.DataFrame,
    z_threshold: float = 5.0,
    n_annotations: int = 4,
) -> plt.Figure:
    """Plot multivariate robust Mahalanobis distance timeline and per-maturity outlier profile."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14.8, 5.2),
        gridspec_kw={"width_ratios": [1.65, 1.0]},
    )

    # Panel 1: Robust Mahalanobis distance over time.
    ax0 = axes[0]
    _shade_regimes(ax0, mahalanobis_df.index.max())

    mahal_robust = mahalanobis_df["Mahal_Robust"]
    threshold = float(mahalanobis_df["Threshold_999"].iloc[0])
    outliers = mahalanobis_df[mahalanobis_df["Is_Robust_Outlier"]]

    ax0.plot(
        mahalanobis_df.index,
        mahal_robust,
        linewidth=0.85,
        color="#34495e",
        alpha=0.75,
        label="Robust Mahalanobis (Winsorized LW)",
    )
    ax0.scatter(
        outliers.index,
        outliers["Mahal_Robust"],
        s=14,
        color="#c0392b",
        alpha=0.75,
        zorder=4,
        label=f"Outliers ({len(outliers)} days, {100.0 * len(outliers) / len(mahalanobis_df):.1f}%)",
    )
    ax0.axhline(
        threshold,
        color="#c0392b",
        linestyle="--",
        linewidth=1.1,
        label=rf"$\chi^2_{{p,0.999}}$ cutoff ({threshold:.2f})",
    )

    # Annotate top distinct peaks separated by at least 180 calendar days to prevent overlap.
    mod_z = compute_modified_zscores(df_changes)
    annotated_dates: list[pd.Timestamp] = []
    for dt in mahal_robust.sort_values(ascending=False).index:
        if len(annotated_dates) >= n_annotations:
            break
        if all(abs((dt - prev).days) >= 180 for prev in annotated_dates):
            annotated_dates.append(dt)

    for rank, dt in enumerate(sorted(annotated_dates)):
        y_val = float(mahal_robust.loc[dt])
        peak_tenor = str(mod_z.loc[dt].abs().idxmax())
        peak_dy = float(df_changes.loc[dt, peak_tenor])
        if y_val >= 0.7 * float(mahal_robust.max()):
            offset_x, offset_y = 18, -6
        else:
            offset_y = 14 if rank % 2 == 0 else -24
            offset_x = 12 if dt.year < 2020 else -82
        ax0.annotate(
            f"{dt.strftime('%Y-%m-%d')}\n({peak_tenor}: {peak_dy:+.0f} bps)",
            xy=(dt, y_val),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            fontsize=8.2,
            color="#2c3e50",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#bdc3c7", "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": "#7f8c8d", "lw": 0.8},
            zorder=5,
        )

    if float(mahal_robust.max()) / max(threshold, 1e-6) > 8.0:
        ax0.set_yscale("log")
        ax0.set_ylim(top=float(mahal_robust.max()) * 2.1)
        ax0.set_ylabel("Robust Mahalanobis Distance (log scale)")
    else:
        ax0.set_ylim(top=float(mahal_robust.max()) * 1.18)
        ax0.set_ylabel("Robust Mahalanobis Distance")

    ax0.set_title("Multivariate Daily Curve Anomalies (Robust Mahalanobis)", fontsize=12, fontweight="bold")
    ax0.set_xlabel("Date")
    ax0.xaxis.set_major_locator(mdates.YearLocator(2))
    ax0.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax0.legend(loc="upper right", frameon=True, fontsize=8.8)

    # Panel 2: Per-maturity outlier rate and peak Modified Z-score.
    ax1 = axes[1]
    cols = list(df_changes.columns)
    x_pos = np.arange(len(cols))
    outlier_pct = 100.0 * (mod_z.abs() > z_threshold).mean(axis=0)
    max_mod_z = mod_z.abs().max(axis=0)

    bars = ax1.bar(
        x_pos,
        outlier_pct.values,
        width=0.62,
        color="#2980b9",
        alpha=0.8,
        label=f"Days with |M| > {z_threshold:g} (%)",
    )
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(cols, rotation=45, ha="right")
    ax1.set_ylim(0.0, float(outlier_pct.max()) * 1.18)
    ax1.set_ylabel(f"Outlier Rate |M| > {z_threshold:g} (%)", color="#1f618d")
    ax1.tick_params(axis="y", labelcolor="#1f618d")
    ax1.set_xlabel("Maturity")
    ax1.set_title("Univariate Tail Incidence & Severity by Maturity", fontsize=12, fontweight="bold")

    ax1_twin = ax1.twinx()
    ax1_twin.grid(False)
    line = ax1_twin.plot(
        x_pos,
        max_mod_z.values,
        color="#c0392b",
        marker="D",
        markersize=5.2,
        linewidth=1.6,
        label="Peak |Modified Z-score|",
    )
    if float(max_mod_z.max()) > 30.0:
        ax1_twin.set_yscale("log")
        ax1_twin.set_ylim(top=float(max_mod_z.max()) * 1.55)
        ax1_twin.set_ylabel("Peak |Modified Z-score| (log scale)", color="#c0392b")
    else:
        ax1_twin.set_ylim(top=float(max_mod_z.max()) * 1.18)
        ax1_twin.set_ylabel("Peak |Modified Z-score|", color="#c0392b")
    ax1_twin.tick_params(axis="y", labelcolor="#c0392b")

    handles = [bars, line[0]]
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc="upper center", frameon=True, fontsize=8.5)

    fig.tight_layout()
    return fig


def plot_extreme_curve_case_studies(
    df_wide: pd.DataFrame,
    df_changes: pd.DataFrame,
    case_tenors: tuple[str, ...] = ("3M", "30Y", "10Y"),
) -> plt.Figure:
    """Plot spot curves on t-1, t, and t+1 around peak shocks for selected wing and belly maturities."""
    cols = list(df_wide.columns)
    x_pos = np.arange(len(cols))

    selected_cases: list[tuple[str, pd.Timestamp]] = []
    used_dates: set[pd.Timestamp] = set()
    for tenor in case_tenors:
        if tenor not in df_changes.columns:
            continue
        ranked_dates = df_changes[tenor].abs().sort_values(ascending=False).index
        for dt in ranked_dates:
            if dt not in used_dates:
                selected_cases.append((tenor, dt))
                used_dates.add(dt)
                break

    sns.set_theme(style="whitegrid", context="notebook")
    n_cases = len(selected_cases)
    fig, axes = plt.subplots(1, n_cases, figsize=(5.0 * n_cases, 4.6))
    if n_cases == 1:
        axes = [axes]

    for ax, (tenor, dt) in zip(axes, selected_cases):
        pos = df_wide.index.get_loc(dt)
        if not isinstance(pos, int):
            continue

        t_idx = cols.index(tenor)
        ax.axvspan(t_idx - 0.38, t_idx + 0.38, color="#f9e79f", alpha=0.45, zorder=0)

        if pos > 0:
            prev_dt = df_wide.index[pos - 1]
            ax.plot(
                x_pos,
                df_wide.iloc[pos - 1].values,
                color="#7f8c8d",
                linestyle="--",
                marker="o",
                markersize=4.0,
                linewidth=1.4,
                label=f"t-1 ({prev_dt.strftime('%Y-%m-%d')})",
            )

        ax.plot(
            x_pos,
            df_wide.iloc[pos].values,
            color="#c0392b",
            linestyle="-",
            marker="s",
            markersize=4.8,
            linewidth=2.0,
            label=f"t   ({dt.strftime('%Y-%m-%d')})",
        )

        next_dy_str = "n/a"
        if pos + 1 < len(df_wide):
            next_dt = df_wide.index[pos + 1]
            ax.plot(
                x_pos,
                df_wide.iloc[pos + 1].values,
                color="#1f77b4",
                linestyle="-.",
                marker="^",
                markersize=4.3,
                linewidth=1.5,
                label=f"t+1 ({next_dt.strftime('%Y-%m-%d')})",
            )
            if next_dt in df_changes.index:
                next_dy_str = f"{float(df_changes.loc[next_dt, tenor]):+.1f} bps"

        dy_t = float(df_changes.loc[dt, tenor])
        neighbors = []
        if t_idx > 0:
            neighbors.append(float(df_changes.loc[dt, cols[t_idx - 1]]))
        if t_idx < len(cols) - 1:
            neighbors.append(float(df_changes.loc[dt, cols[t_idx + 1]]))
        nbr_diff = abs(dy_t - float(np.mean(neighbors))) if neighbors else float("nan")

        info_text = (
            f"{tenor} Δy(t): {dy_t:+.1f} bps  |  "
            f"Δy(t+1): {next_dy_str}  |  "
            f"|Δy−Δy_nbr|: {nbr_diff:.1f} bps"
        )
        ax.margins(y=0.14)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(cols, rotation=45, ha="right")
        ax.set_title(
            f"Peak {tenor} Shock: {dt.strftime('%Y-%m-%d')}\n{info_text}",
            fontsize=9.8,
            fontweight="bold",
        )
        ax.set_xlabel("Maturity")
        ax.set_ylabel("Spot Yield (%)")
        ax.legend(loc="best", frameon=True, fontsize=8.0)

    fig.suptitle(
        "Curve Shape Around Peak Daily Shocks: NSS Wing Artifacts (3M, 30Y) vs. Broad Shock (10Y)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig
