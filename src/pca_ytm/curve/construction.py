"""Yield curve matrix construction and period segmentation utilities."""

from typing import Any

import pandas as pd

from pca_ytm.utils.config import load_config

TENOR_TO_YEARS: dict[str, float] = {
    "3M": 0.25,
    "6M": 0.5,
    "1Y": 1.0,
    "2Y": 2.0,
    "3Y": 3.0,
    "5Y": 5.0,
    "7Y": 7.0,
    "10Y": 10.0,
    "15Y": 15.0,
    "20Y": 20.0,
    "30Y": 30.0,
}

ORDERED_TENORS: list[str] = list(TENOR_TO_YEARS.keys())


def construct_yield_curve_matrix(
    df_clean: pd.DataFrame,
    tenors: list[str] | None = None,
    dropna: bool = True,
) -> pd.DataFrame:
    """Pivot cleaned long-format yield observations into a wide date x maturity matrix."""
    target_tenors = tenors if tenors is not None else ORDERED_TENORS
    filtered = df_clean[df_clean["maturity"].isin(target_tenors)].copy()

    df_wide = filtered.pivot(index="date", columns="maturity", values="yield")
    available_ordered = [t for t in target_tenors if t in df_wide.columns]
    df_wide = df_wide[available_ordered].sort_index()

    if dropna:
        df_wide = df_wide.dropna(how="any")

    df_wide.index = pd.to_datetime(df_wide.index)
    df_wide.index.name = "date"
    df_wide.columns.name = "maturity"
    return df_wide


def slice_period(
    df: pd.DataFrame,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Slice a DatetimeIndex DataFrame between start_date and end_date inclusive."""
    return df.loc[start_date:end_date].copy()


def _split_by_config_windows(
    df: pd.DataFrame,
    windows: dict[str, dict[str, Any]],
) -> dict[str, pd.DataFrame]:
    """Split a DataFrame into labeled slices defined by start/end windows."""
    result: dict[str, pd.DataFrame] = {}
    for key, spec in windows.items():
        label = spec.get("label", key)
        result[label] = slice_period(
            df,
            start_date=spec.get("start"),
            end_date=spec.get("end"),
        )
    return result


def split_by_regimes(
    df: pd.DataFrame,
    regimes: dict[str, dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Split a curve or changes DataFrame into study regimes defined in configs/data.yaml."""
    if regimes is None:
        cfg = load_config("data.yaml")
        regimes = cfg["regimes"]
    return _split_by_config_windows(df, regimes)


def split_by_stress_periods(
    df: pd.DataFrame,
    stress_periods: dict[str, dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Extract configured financial stress windows from a DatetimeIndex DataFrame."""
    if stress_periods is None:
        cfg = load_config("data.yaml")
        stress_periods = cfg["stress_periods"]
    return _split_by_config_windows(df, stress_periods)
