"""High-level loader for cached or freshly downloaded ECB yield curve matrices."""

import pandas as pd

from pca_ytm.curve.construction import construct_yield_curve_matrix
from pca_ytm.data.cleaning import clean_raw_yield_data
from pca_ytm.data.ecb import fetch_ecb_yield_curve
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
