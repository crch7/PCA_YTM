"""Yield curve transformations, spread metrics, and descriptive statistics."""

import pandas as pd


def compute_yield_changes(
    df_wide: pd.DataFrame,
    scale_bps: bool = True,
) -> pd.DataFrame:
    """Compute daily first differences of spot yields (in bps by default)."""
    changes = df_wide.diff().dropna(how="any")
    if scale_bps:
        changes = changes * 100.0
    changes.index.name = df_wide.index.name or "date"
    changes.columns.name = df_wide.columns.name or "maturity"
    return changes


def compute_curve_spreads(
    df_wide: pd.DataFrame,
    scale_bps: bool = True,
) -> pd.DataFrame:
    """Compute level, slope, and butterfly curvature indicators from the wide curve matrix."""
    factor = 100.0 if scale_bps else 1.0
    spreads = pd.DataFrame(index=df_wide.index)

    if "10Y" in df_wide.columns:
        spreads["Level_10Y"] = df_wide["10Y"]
    spreads["Mean_Curve"] = df_wide.mean(axis=1)

    if {"10Y", "3M"}.issubset(df_wide.columns):
        spreads["Slope_10Y_3M"] = (df_wide["10Y"] - df_wide["3M"]) * factor
    if {"10Y", "2Y"}.issubset(df_wide.columns):
        spreads["Slope_10Y_2Y"] = (df_wide["10Y"] - df_wide["2Y"]) * factor
    if {"30Y", "10Y"}.issubset(df_wide.columns):
        spreads["Slope_30Y_10Y"] = (df_wide["30Y"] - df_wide["10Y"]) * factor
    if {"2Y", "5Y", "10Y"}.issubset(df_wide.columns):
        spreads["Butterfly_2Y_5Y_10Y"] = (
            2.0 * df_wide["5Y"] - (df_wide["2Y"] + df_wide["10Y"])
        ) * factor
    if {"2Y", "10Y", "30Y"}.issubset(df_wide.columns):
        spreads["Butterfly_2Y_10Y_30Y"] = (
            2.0 * df_wide["10Y"] - (df_wide["2Y"] + df_wide["30Y"])
        ) * factor

    return spreads


def compute_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics including skewness, kurtosis, and AR(1) autocorrelation."""
    stats = pd.DataFrame(index=df.columns)
    stats["Count"] = df.count()
    stats["Mean"] = df.mean()
    stats["Std"] = df.std()
    stats["Min"] = df.min()
    stats["25%"] = df.quantile(0.25)
    stats["Median"] = df.median()
    stats["75%"] = df.quantile(0.75)
    stats["Max"] = df.max()
    stats["Skewness"] = df.skew()
    stats["Kurtosis"] = df.kurtosis()
    stats["AR(1)"] = pd.Series(
        {col: df[col].autocorr(lag=1) for col in df.columns},
        index=df.columns,
    )
    stats.index.name = "maturity"
    return stats


def build_regime_comparison_table(
    regimes_levels: dict[str, pd.DataFrame],
    regimes_changes: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Build a summary comparison table across the full sample and each study regime."""
    key_tenors = ["3M", "2Y", "5Y", "10Y", "30Y"]
    rows: list[dict[str, object]] = []

    for label, df_lvl in regimes_levels.items():
        df_chg = regimes_changes[label]
        spreads = compute_curve_spreads(df_lvl, scale_bps=True)

        row: dict[str, object] = {
            "Regime": label,
            "Obs_Levels": len(df_lvl),
            "Obs_Changes": len(df_chg),
            "Start_Date": df_lvl.index.min().strftime("%Y-%m-%d"),
            "End_Date": df_lvl.index.max().strftime("%Y-%m-%d"),
        }

        for tenor in key_tenors:
            if tenor in df_lvl.columns:
                row[f"Mean_{tenor}_(%)"] = df_lvl[tenor].mean()
        for tenor in key_tenors:
            if tenor in df_chg.columns:
                row[f"Std_dY_{tenor}_(bps)"] = df_chg[tenor].std()

        if "Slope_10Y_3M" in spreads.columns:
            row["Mean_Slope_10Y_3M_(bps)"] = spreads["Slope_10Y_3M"].mean()
        if "Slope_10Y_2Y" in spreads.columns:
            row["Mean_Slope_10Y_2Y_(bps)"] = spreads["Slope_10Y_2Y"].mean()
        if "Butterfly_2Y_5Y_10Y" in spreads.columns:
            row["Mean_Fly_2Y5Y10Y_(bps)"] = spreads["Butterfly_2Y_5Y_10Y"].mean()

        rows.append(row)

    return pd.DataFrame(rows).set_index("Regime")
