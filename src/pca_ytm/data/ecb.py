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


NSS_PARAMETERS: list[str] = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]


def fetch_ecb_nss_parameters(
    start_date: str | None = None,
    end_date: str | None = None,
    save_raw: bool = True,
) -> pd.DataFrame:
    """Download historical ECB AAA Nelson-Siegel-Svensson parameters (continuous compounding)."""
    cfg = load_config("data.yaml")
    nss_cfg = cfg["source"].get("nss_parameters", {})
    prefix = nss_cfg.get("series_prefix", "YC.B.U2.EUR.4F.G_N_A.SV_C_YM.")
    params = list(nss_cfg.get("parameters", NSS_PARAMETERS))
    effective_start = start_date if start_date is not None else cfg["date_range"]["start"]
    effective_end = end_date if end_date is not None else cfg["date_range"].get("end")

    frames: list[pd.DataFrame] = []
    for param in params:
        series_key = f"{prefix}{param}"
        kwargs: dict[str, Any] = {"start": effective_start}
        if effective_end is not None:
            kwargs["end"] = effective_end
        raw = ecbdata.get_series(series_key, **kwargs)
        if raw is None or raw.empty:
            raise ValueError(f"No observations returned by ECB for NSS parameter {series_key}")
        df_p = raw[["TIME_PERIOD", "OBS_VALUE"]].rename(
            columns={"TIME_PERIOD": "date", "OBS_VALUE": "value"}
        )
        df_p["parameter"] = param
        df_p["series_key"] = series_key
        frames.append(df_p)

    df_raw = pd.concat(frames, ignore_index=True)
    df_raw["date"] = pd.to_datetime(df_raw["date"])
    df_raw["value"] = pd.to_numeric(df_raw["value"], errors="coerce")
    df_raw = df_raw.dropna(subset=["date", "value"]).drop_duplicates(
        subset=["date", "parameter"], keep="last"
    )

    if save_raw:
        raw_cfg = cfg["storage"]["nss_raw"]
        out_path = get_project_root() / raw_cfg["directory"] / raw_cfg["filename"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_raw.to_parquet(out_path, index=False)

    df_wide = df_raw.pivot(index="date", columns="parameter", values="value")
    ordered = [p for p in params if p in df_wide.columns]
    df_wide = df_wide[ordered].sort_index().dropna(how="any")
    df_wide.index = pd.to_datetime(df_wide.index)
    df_wide.index.name = "date"
    df_wide.columns.name = "parameter"
    return df_wide


def fetch_ecb_overnight_rate(
    start_date: str | None = None,
    end_date: str | None = None,
    splice_date: str | None = None,
    save_raw: bool = True,
) -> pd.DataFrame:
    """Download and splice EONIA and EURSTR overnight rates (ACT/360, percent) from ECB."""
    cfg = load_config("data.yaml")
    on_cfg = cfg["source"].get("overnight_rate", {})
    eonia_key = on_cfg.get("eonia_key", "EON.D.EONIA_TO.RATE")
    estr_key = on_cfg.get("estr_key", "EST.B.EU000A2X2A25.WT")
    effective_splice = pd.Timestamp(
        splice_date if splice_date is not None else on_cfg.get("splice_date", "2019-10-01")
    )
    effective_start = start_date if start_date is not None else cfg["date_range"]["start"]
    effective_end = end_date if end_date is not None else cfg["date_range"].get("end")

    eonia_kwargs: dict[str, Any] = {"start": effective_start}
    if effective_end is not None:
        eonia_kwargs["end"] = effective_end
    raw_eonia = ecbdata.get_series(eonia_key, **eonia_kwargs)
    if raw_eonia is None or raw_eonia.empty:
        raise ValueError(f"No observations returned by ECB for EONIA {eonia_key}")
    df_eonia = raw_eonia[["TIME_PERIOD", "OBS_VALUE"]].rename(
        columns={"TIME_PERIOD": "date", "OBS_VALUE": "overnight_rate_pct"}
    )
    df_eonia["date"] = pd.to_datetime(df_eonia["date"])
    df_eonia["overnight_rate_pct"] = pd.to_numeric(df_eonia["overnight_rate_pct"], errors="coerce")
    df_eonia["source_series"] = eonia_key

    estr_start = effective_splice.strftime("%Y-%m-%d")
    estr_kwargs: dict[str, Any] = {"start": estr_start}
    if effective_end is not None:
        estr_kwargs["end"] = effective_end
    raw_estr = ecbdata.get_series(estr_key, **estr_kwargs)
    if raw_estr is None or raw_estr.empty:
        raise ValueError(f"No observations returned by ECB for EURSTR {estr_key}")
    df_estr = raw_estr[["TIME_PERIOD", "OBS_VALUE"]].rename(
        columns={"TIME_PERIOD": "date", "OBS_VALUE": "overnight_rate_pct"}
    )
    df_estr["date"] = pd.to_datetime(df_estr["date"])
    df_estr["overnight_rate_pct"] = pd.to_numeric(df_estr["overnight_rate_pct"], errors="coerce")
    df_estr["source_series"] = estr_key

    df_raw_all = pd.concat([df_eonia, df_estr], ignore_index=True).dropna(
        subset=["date", "overnight_rate_pct"]
    )
    if save_raw:
        raw_cfg = cfg["storage"]["overnight_raw"]
        out_path = get_project_root() / raw_cfg["directory"] / raw_cfg["filename"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_raw_all.to_parquet(out_path, index=False)

    eonia_pre = df_eonia[df_eonia["date"] < effective_splice].dropna(
        subset=["date", "overnight_rate_pct"]
    )
    estr_post = df_estr[df_estr["date"] >= effective_splice].dropna(
        subset=["date", "overnight_rate_pct"]
    )
    spliced = (
        pd.concat([eonia_pre, estr_post], ignore_index=True)
        .drop_duplicates(subset=["date"], keep="last")
        .set_index("date")
        .sort_index()
    )
    spliced.index.name = "date"
    return spliced[["overnight_rate_pct", "source_series"]]
