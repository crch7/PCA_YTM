"""Data cleaning and normalization for raw ECB yield curve observations."""

import pandas as pd

from pca_ytm.utils.config import get_project_root, load_config


def clean_raw_yield_data(
    df_raw: pd.DataFrame,
    save_interim: bool = True,
) -> pd.DataFrame:
    """Parse dates and yields, remove missing/duplicate observations, and sort chronologically."""
    df = df_raw.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["yield"] = pd.to_numeric(df["yield"], errors="coerce").astype(float)

    df = df.dropna(subset=["date", "yield"])
    df = df.drop_duplicates(subset=["date", "maturity"], keep="last")
    df = df.sort_values(by=["date", "maturity_years"], kind="mergesort").reset_index(drop=True)

    if save_interim:
        cfg = load_config("data.yaml")
        interim_cfg = cfg["storage"]["interim"]
        out_path = get_project_root() / interim_cfg["directory"] / interim_cfg["filename"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)

    return df
