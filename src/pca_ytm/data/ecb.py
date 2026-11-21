"""ECB Data Portal acquisition utilities using the official ecbdata package."""

from typing import Any

import pandas as pd
from ecbdata import ecbdata

from pca_ytm.utils.config import get_project_root, load_config

SERIES_PREFIX = "YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_"

DEFAULT_TENOR_YEARS: dict[str, float] = {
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


def build_series_key(tenor: str, prefix: str = SERIES_PREFIX) -> str:
    """Construct the full ECB SDMX series key for a given maturity tenor."""
    return f"{prefix}{tenor}"


def fetch_single_tenor(
    tenor: str,
    start_date: str = "2004-09-06",
    end_date: str | None = None,
    prefix: str = SERIES_PREFIX,
    tenor_years_map: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Download historical AAA spot rate observations for a single tenor from ECB."""
    series_key = build_series_key(tenor, prefix=prefix)
    kwargs: dict[str, Any] = {"start": start_date}
    if end_date is not None:
        kwargs["end"] = end_date

    raw = ecbdata.get_series(series_key, **kwargs)
    if raw is None or raw.empty:
        raise ValueError(f"No observations returned by ECB for series {series_key}")

    years_map = tenor_years_map or DEFAULT_TENOR_YEARS
    df = raw[["TIME_PERIOD", "OBS_VALUE"]].rename(
        columns={"TIME_PERIOD": "date", "OBS_VALUE": "yield"}
    )
    df["maturity"] = tenor
    df["maturity_years"] = float(years_map.get(tenor, float("nan")))
    df["series_key"] = series_key
    return df


def fetch_ecb_yield_curve(
    tenors: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    save_raw: bool = True,
) -> pd.DataFrame:
    """Download all configured tenors of the ECB AAA spot curve and optionally save raw Parquet."""
    cfg = load_config("data.yaml")
    prefix = cfg["source"].get("series_prefix", SERIES_PREFIX)
    tenor_years_map = cfg["curve"].get("tenors", DEFAULT_TENOR_YEARS)

    target_tenors = tenors if tenors is not None else list(tenor_years_map.keys())
    effective_start = start_date if start_date is not None else cfg["date_range"]["start"]
    effective_end = end_date if end_date is not None else cfg["date_range"].get("end")

    frames = [
        fetch_single_tenor(
            tenor=tenor,
            start_date=effective_start,
            end_date=effective_end,
            prefix=prefix,
            tenor_years_map=tenor_years_map,
        )
        for tenor in target_tenors
    ]
    df_raw = pd.concat(frames, ignore_index=True)

    if save_raw:
        raw_cfg = cfg["storage"]["raw"]
        out_path = get_project_root() / raw_cfg["directory"] / raw_cfg["filename"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_raw.to_parquet(out_path, index=False)

    return df_raw
