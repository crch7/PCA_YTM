"""Unit tests for the ECB data pipeline, cleaning, and validation."""

import pandas as pd
import pytest

from pca_ytm.curve.construction import ORDERED_TENORS
from pca_ytm.data import (
    SERIES_PREFIX,
    build_series_key,
    clean_raw_yield_data,
    load_yield_curve,
    validate_yield_curve_matrix,
)
from pca_ytm.utils.config import get_project_root, load_config


def test_config_and_series_key() -> None:
    cfg = load_config("data.yaml")
    assert cfg["source"]["series_prefix"] == SERIES_PREFIX
    assert list(cfg["curve"]["tenors"].keys()) == ORDERED_TENORS
    assert build_series_key("10Y") == "YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y"


def test_clean_raw_yield_data_deduplicates_and_sorts() -> None:
    raw = pd.DataFrame(
        {
            "date": ["2024-01-03", "2024-01-02", "2024-01-02", "2024-01-04"],
            "yield": ["2.5", "2.1", "2.2", None],
            "maturity": ["10Y", "10Y", "10Y", "10Y"],
            "maturity_years": [10.0, 10.0, 10.0, 10.0],
        }
    )
    cleaned = clean_raw_yield_data(raw, save_interim=False)
    assert len(cleaned) == 2
    assert list(cleaned["date"]) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    assert cleaned.loc[0, "yield"] == pytest.approx(2.2)


def test_validate_yield_curve_matrix_rejects_bad_index() -> None:
    dates = pd.to_datetime(["2024-01-03", "2024-01-02"])
    df = pd.DataFrame({t: [1.0, 2.0] for t in ORDERED_TENORS}, index=dates)
    with pytest.raises(ValueError, match="ascending chronological order"):
        validate_yield_curve_matrix(df)


def test_downloaded_processed_dataset() -> None:
    root = get_project_root()
    assert (root / "data/raw/ecb_aaa_spot_raw.parquet").exists()
    assert (root / "data/interim/ecb_aaa_spot_interim.parquet").exists()
    assert (root / "data/processed/ecb_aaa_spot_wide.parquet").exists()

    df_wide = load_yield_curve(force_download=False)
    assert list(df_wide.columns) == ORDERED_TENORS
    assert len(df_wide) > 5000
    assert df_wide.index.min() == pd.Timestamp("2004-09-06")

    summary = validate_yield_curve_matrix(df_wide)
    assert (summary["Missing"] == 0).all()
