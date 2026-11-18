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

**Current stage:** Project setup and architectural design.

The initial development stages will focus on ECB data acquisition, yield curve construction and PCA analysis.

## Authors
 - Anxo Brandan Herrera Castro
 - César Ramírez Chaves
Project developed as a collaborative quantitative finance research project.