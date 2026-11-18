# Data Dictionary

## 1. Overview

This document defines the data structures, naming conventions and variables used throughout PCA_YTM.

The initial dataset will contain historical ECB euro area zero-coupon yield curves.

## 2. Raw Data

Raw data represents the original observations downloaded from the ECB.

The original observations must be preserved without applying analytical transformations.

Expected information:

| Variable | Description |
|---|---|
| `date` | Observation date |
| `maturity` | Time to maturity |
| `yield` | Observed interest rate |
| `curve_type` | Curve classification |
| `source` | Original data source |

The exact structure will depend on the ECB data format.

## 3. Processed Yield Curve Data

The processed dataset will use a wide-format representation.

Each row represents one observation date and each maturity is represented by a separate column.

Example:

| date | 3M | 6M | 1Y | 2Y | 5Y | 10Y | 30Y |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2024-01-02 | ... | ... | ... | ... | ... | ... | ... |
| 2024-01-03 | ... | ... | ... | ... | ... | ... | ... |
| 2024-01-04 | ... | ... | ... | ... | ... | ... | ... |

All interest rates must use a consistent unit, initially percentage points.

## 4. Naming Conventions

The following naming conventions will be used:

| Concept | Convention |
|---|---|
| Observation date | `date` |
| Three-month maturity | `3M` |
| Six-month maturity | `6M` |
| One-year maturity | `1Y` |
| Two-year maturity | `2Y` |
| Five-year maturity | `5Y` |
| Ten-year maturity | `10Y` |
| Fifteen-year maturity | `15Y` |
| Twenty-year maturity | `20Y` |
| Thirty-year maturity | `30Y` |

Additional maturities may be incorporated when supported by the selected ECB dataset.

## 5. Derived Variables

The following variables may be generated during preprocessing and analysis:

| Variable | Description |
|---|---|
| `yield_change` | Change in yield between consecutive observations |
| `yield_spread` | Difference between yields at two maturities |
| `pc1` | First principal component score |
| `pc2` | Second principal component score |
| `pc3` | Third principal component score |
| `explained_variance` | Explained variance ratio |
| `cumulative_variance` | Cumulative explained variance |

Factor scores and loadings must be stored separately or clearly identified by their dimensions.

## 6. Data Storage

The project will use the following storage organization:

### Raw

Original ECB downloads.

### Interim

Cleaned and normalized observations before final curve construction.

### Processed

Validated yield curve matrices ready for statistical analysis.

## 7. Data Quality Requirements

All datasets must satisfy the following requirements:

- Unique observation dates for each curve.
- Consistent maturity definitions.
- Chronologically ordered observations.
- Consistent interest rate units.
- Explicit treatment of missing observations.
- No undocumented interpolation.
- No future information introduced into historical observations.

## 8. Dataset Metadata

Each processed dataset should document:

- Data source.
- Download date.
- Observation period.
- Curve classification.
- Maturity grid.
- Frequency.
- Units.
- Preprocessing operations.
- Missing value treatment.
- Dataset version.