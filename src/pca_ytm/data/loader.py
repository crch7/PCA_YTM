"""High-level loader for cached or freshly downloaded ECB yield curve matrices."""

import pandas as pd

from pca_ytm.curve.construction import construct_yield_curve_matrix
from pca_ytm.data.cleaning import clean_raw_yield_data
from pca_ytm.data.ecb import (
    fetch_ecb_nss_parameters,
    fetch_ecb_overnight_rate,
    fetch_ecb_yield_curve,
)
from pca_ytm.utils.config import get_project_root, load_config


def load_yield_curve(force_download: bool = False) -> pd.DataFrame:
    """Load processed wide yield curve matrix, fetching from ECB API if absent or forced."""
    cfg = load_config("data.yaml")
    proc_cfg = cfg["storage"]["processed"]
    processed_path = get_project_root() / proc_cfg["directory"] / proc_cfg["filename"]

    if processed_path.exists() and not force_download:
        df_wide = pd.read_parquet(processed_path)
        df_wide.index = pd.to_datetime(df_wide.index)
        df_wide = df_wide.sort_index()
        df_wide.index.name = "date"
        df_wide.columns.name = "maturity"
        return df_wide

    tenors = list(cfg["curve"]["tenors"].keys())
    df_raw = fetch_ecb_yield_curve(
        tenors=tenors,
        start_date=cfg["date_range"]["start"],
        end_date=cfg["date_range"].get("end"),
        save_raw=True,
    )
    df_clean = clean_raw_yield_data(df_raw, save_interim=True)
    df_wide = construct_yield_curve_matrix(df_clean, tenors=tenors, dropna=True)

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df_wide.to_parquet(processed_path)
    return df_wide


def load_nss_parameters(
    index: pd.DatetimeIndex | None = None,
    force_download: bool = False,
) -> pd.DataFrame:
    """Load cached ECB AAA Nelson-Siegel-Svensson parameters, downloading if absent or forced."""
    cfg = load_config("data.yaml")
    proc_cfg = cfg["storage"]["nss_processed"]
    processed_path = get_project_root() / proc_cfg["directory"] / proc_cfg["filename"]

    if processed_path.exists() and not force_download:
        df_nss = pd.read_parquet(processed_path)
        df_nss.index = pd.to_datetime(df_nss.index)
        df_nss = df_nss.sort_index()
    else:
        df_nss = fetch_ecb_nss_parameters(
            start_date=cfg["date_range"]["start"],
            end_date=cfg["date_range"].get("end"),
            save_raw=True,
        )
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        df_nss.to_parquet(processed_path)

    df_nss.index.name = "date"
    df_nss.columns.name = "parameter"
    if index is not None:
        df_nss = df_nss.reindex(index).ffill().bfill()
    return df_nss


def load_overnight_rate(
    index: pd.DatetimeIndex | None = None,
    force_download: bool = False,
) -> pd.Series:
    """Load cached spliced EONIA/EURSTR overnight financing rate (in percent, ACT/360)."""
    cfg = load_config("data.yaml")
    proc_cfg = cfg["storage"]["overnight_processed"]
    processed_path = get_project_root() / proc_cfg["directory"] / proc_cfg["filename"]

    if processed_path.exists() and not force_download:
        df_on = pd.read_parquet(processed_path)
        df_on.index = pd.to_datetime(df_on.index)
        df_on = df_on.sort_index()
    else:
        df_on = fetch_ecb_overnight_rate(
            start_date=cfg["date_range"]["start"],
            end_date=cfg["date_range"].get("end"),
            save_raw=True,
        )
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        df_on.to_parquet(processed_path)

    series = df_on["overnight_rate_pct"].astype(float)
    series.index.name = "date"
    series.name = "overnight_rate_pct"
    if index is not None:
        series = series.reindex(index).ffill().bfill()
    return series
