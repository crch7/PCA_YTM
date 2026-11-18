
# PCA_YTM

## Overview

This project explores the application of Principal
Component Analysis (PCA) to Yield to Maturity (YTM)
curves.

The objective is to study the main factors driving
interest rate movements and investigate their
applications in quantitative finance and risk analysis.

## Project Structure

- `configs/`: Project configuration files.
- `data/`: Raw, intermediate and processed datasets.
- `docs/`: Project methodology and documentation.
- `notebooks/`: Exploratory analysis and experiments.
- `reports/`: Generated figures and results.
- `src/pca_ytm/`: Main Python package.
- `tests/`: Unit and integration tests.

## Installation

### Requirements

- Python 3.14.3
- uv

### Setup

Clone the repository:

```bash
git clone https://github.com/crch7/PCA_YTM.git
cd PCA_YTM
```

Create the environment and install dependencies:

```bash
uv sync
```

Activate the virtual environment in PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

## Development

The project uses a `src/` layout and separates
data processing, yield curve construction, PCA,
risk analysis, signals and backtesting.

## Authors

- Anxo Brandan Herrera Castro
- César Ramírez Chaves
