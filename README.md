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

**Current stage:** Complete end-to-end research pipeline implemented (`data`, `curve`, `pca`, `stats`, `risk`, `signals`, `backtest`, `viz`), including the `2Y–5Y–10Y` PCA/ROBPCA-neutral butterfly relative-value backtest (`2004–2026`), forensic V1 diagnostics, and the cost-aware Iteration V2 evaluated via **Rolling Walk-Forward Optimization (`4Y -> 1Y`, 100% OOS `2010–2026`)** with positive net excess returns (`Classic PCA WFO: +1,998 EUR, Sharpe +0.21, PF 2.37, c* = 0.454 bps`; `ROBPCA WFO: +685 EUR, PF 1.53, c* = 0.242 bps` vs. `Naive WFO: -501 EUR, c* = 0.097 bps`).

## Next Steps & Future Improvements

While Rolling Walk-Forward V2 achieves positive net OOS returns on ECB zero-coupon curves by enforcing locked-weight exit tracking, an OU-aligned equilibrium window (`W_z = 126`), a catastrophe stop (`6.0 · MAD`), annual defensive cash gating, and a dynamic cost hurdle, trade frequency on Nelson-Siegel-Svensson smoothed curves remains selective (`8–9` high-conviction trades across 17 OOS years). Future work to scale executable alpha focuses on:

1. **Real-Time & Unsmoothed Market Data Sources:** Connect the V2 engine to live/intraday unsmoothed quotes—such as Eurex government bond futures (*Schatz*, *Bobl*, *Bund*), `€STR` OIS swap butterfly packages, or ISIN-level MTS/Bloomberg cash bond `bid/ask` and repo specialness feeds—to capture daily microstructural dislocations smoothed away by Svensson fitting.
2. **Smooth Robust Covariance Updating:** Combine ROBPCA clean-subset selection with causal covariance smoothing to merge `Classic PCA`'s minimal variance leakage (`2.80%`) with `ROBPCA`'s crisis and ZLB conditioning resilience (`1.01%` ill-conditioned days).
3. **Cross-Credit Sovereign Fragmentation (`AAA` vs. `All-Rated`):** Extend `data/` to ingest the ECB `All-Rated` yield curve alongside `AAA` to model sovereign spread factors and hedged peripheral-vs-core relative value.

## Authors
 - Anxo Brandan Herrera Castro
 - César Ramírez Chaves
