"""Validation checks for wide-format yield curve matrices."""

import pandas as pd

from pca_ytm.curve.construction import ORDERED_TENORS


def validate_yield_curve_matrix(
    df_wide: pd.DataFrame,
    expected_tenors: list[str] | None = None,
) -> pd.DataFrame:
    """Validate index ordering, uniqueness, and tenor completeness; return per-tenor summary."""
    if not isinstance(df_wide.index, pd.DatetimeIndex):
        raise ValueError("Yield curve matrix must have a DatetimeIndex.")
    if not df_wide.index.is_monotonic_increasing:
        raise ValueError("Yield curve matrix index must be sorted in ascending chronological order.")
    if not df_wide.index.is_unique:
        raise ValueError("Yield curve matrix index contains duplicate observation dates.")

    tenors = expected_tenors if expected_tenors is not None else ORDERED_TENORS
    missing_cols = [t for t in tenors if t not in df_wide.columns]
    if missing_cols:
        raise ValueError(f"Missing expected maturity columns: {missing_cols}")

    total_rows = len(df_wide)
    rows: list[dict[str, object]] = []
    for tenor in tenors:
        series = df_wide[tenor]
        n_missing = int(series.isna().sum())
        rows.append(
            {
                "Tenor": tenor,
                "Observations": int(series.count()),
                "Missing": n_missing,
                "Missing_Pct": (100.0 * n_missing / total_rows) if total_rows > 0 else 0.0,
                "Start_Date": df_wide.index.min().strftime("%Y-%m-%d") if total_rows > 0 else None,
                "End_Date": df_wide.index.max().strftime("%Y-%m-%d") if total_rows > 0 else None,
                "Min_Yield": float(series.min()),
                "Max_Yield": float(series.max()),
                "Mean_Yield": float(series.mean()),
            }
        )

    return pd.DataFrame(rows).set_index("Tenor")
