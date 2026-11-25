# PCA_YTM

**Principal Component Analysis of European Yield Curves**

## Overview

PCA_YTM is a quantitative finance research project focused on analyzing European interest rate yield curves using Principal Component Analysis (PCA).

The project uses historical zero-coupon yield curve data from the European Central Bank (ECB), targeting maturities between 3 months and 30 years.

The main objective is to identify the principal factors driving yield curve movements and investigate their applications in fixed income risk analysis and systematic trading.

## Research Objectives

- Acquire and process historical ECB yield curve data.
- Analyze the structure and dynamics of European interest rates.
- Apply PCA to yield curve levels and changes.
- Identify and interpret the main yield curve factors.
- Investigate factor-based interest rate risk.
- Develop quantitative trading signals.
- Evaluate systematic strategies through historical backtesting.

## Project Architecture

The project follows a modular Python architecture.

| Module | Responsibility |
|---|---|
| `data` | Data acquisition and preprocessing |
| `curve` | Yield curve construction |
| `pca` | Principal Component Analysis |
| `risk` | Interest rate risk analysis |
| `signals` | Trading signal generation |
| `backtest` | Historical strategy evaluation |
| `viz` | Data visualization |
| `utils` | Shared utilities |

## Technology Stack

- Python 3.14
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Statsmodels
- Matplotlib
- Plotly
- Jupyter
- uv

## Installation

### Requirements

- Python 3.14.3
- uv

### Clone the repository

```bash
git clone https://github.com/crch7/PCA_YTM.git
cd PCA_YTM
```

### Install dependencies

```bash
uv sync
```

### Activate the environment (PowerShell)

```powershell
.venv\Scripts\Activate.ps1
```

## Project Structure

```text
PCA_YTM/
├── configs/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── docs/
├── notebooks/
├── reports/
├── src/
│   └── pca_ytm/
├── tests/
├── .gitignore
├── .python-version
├── pyproject.toml
└── uv.lock
```

## Documentation

Further information is available in the `docs/` directory:

- `architecture.md`: Project architecture.
- `methodology.md`: Financial and statistical methodology.
- `data_dictionary.md`: Data definitions and conventions.
- `decisions.md`: Project decisions and design rationale.

## Development Status

**Current stage:** Complete end-to-end research pipeline implemented (`data`, `curve`, `pca`, `stats`, `risk`, `signals`, `backtest`, `viz`), including the `2Y–5Y–10Y` PCA/ROBPCA-neutral butterfly relative-value backtest (`2004–2026`).

## Next Steps & Future Improvements

Based on the empirical findings from Section 7 of `notebooks/pca_euro_yield_curve.ipynb`, future iterations to turn gross factor alpha (`+8,166 EUR` in `ROBPCA (No Veto)`) into net executable edge focus on:

1. **Real-Time & Unsmoothed Market Data Sources:** Replace daily ECB Nelson-Siegel-Svensson smoothed spot curves with live or intraday unsmoothed quotes—such as Eurex government bond futures (*Schatz*, *Bobl*, *Bund*), `€STR` OIS swaps, or dealer/MTS cash bond feeds—to capture genuine microstructural rich/cheap dislocations above the `~0.09 bps` breakeven half-spread.
2. **Eliminate Discrete ROBPCA Rebalancing Turnover:** Freeze hedge weights during open trades (or smooth ROBPCA covariance estimation across rolling windows) to eliminate the `182` intra-trade rebalances caused by discrete `75%` subset jumps.
3. **Exploit Instead of Vetoing Orthogonal Dislocations (`OD`):** Ablation analysis proved that vetoing *Bad Leverage* days forewent `+1,827 EUR` across 6 trades (`83.3%` hit ratio); future signal rules should treat high-`OD` localized kinks as primary curvature entry opportunities rather than exclusions.
4. **Cross-Credit Sovereign Fragmentation (`AAA` vs. `All-Rated`):** Extend `data/` to ingest the ECB `All-Rated` yield curve alongside `AAA` to model sovereign spread factors and hedged peripheral-vs-core relative value.

## Authors
 - Anxo Brandan Herrera Castro
 - César Ramírez Chaves
