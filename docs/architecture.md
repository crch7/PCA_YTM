# Project Architecture

## 1. Overview

PCA_YTM is a quantitative finance research project focused on the analysis of European interest rate yield curves using Principal Component Analysis (PCA).

The project aims to develop a modular framework that covers the complete research pipeline:

1. Historical yield curve data acquisition.
2. Data cleaning and preprocessing.
3. Yield curve construction and transformation.
4. Principal Component Analysis.
5. Interest rate risk analysis.
6. Trading signal generation.
7. Portfolio construction and backtesting.
8. Performance analysis and visualization.

The initial data source will be the European Central Bank (ECB).

The long-term objective is to extend the statistical analysis into systematic trading strategies based on yield curve dynamics.

## 2. Architectural Principles

The project follows these principles:

- **Modularity:** Each module has a clearly defined responsibility.
- **Separation of concerns:** Data processing, statistical modeling, risk analysis and trading logic remain independent.
- **Reproducibility:** Data transformations and model configurations must be reproducible.
- **Testability:** Core functions must be independently testable.
- **Scalability:** New data sources, models and trading strategies should be incorporated without redesigning the entire architecture.
- **No look-ahead bias:** Historical simulations must only use information available at each point in time.

## 3. Project Structure

### 3.1. Data Module (`data/`)

Responsible for acquiring, loading, cleaning and validating financial data.

Main responsibilities:

- Download historical yield curve data from the ECB.
- Load locally stored datasets.
- Handle missing observations and duplicated records.
- Validate dates, maturities and interest rate values.
- Maintain consistent data formats.

Expected components:

- `ecb.py`: ECB data acquisition.
- `loader.py`: Data loading utilities.
- `cleaning.py`: Data cleaning and preprocessing.
- `validation.py`: Data quality checks.

### 3.2. Curve Module (`curve/`)

Responsible for constructing and transforming yield curves.

Main responsibilities:

- Organize interest rates by maturity.
- Construct consistent maturity grids.
- Interpolate missing maturity points when justified.
- Calculate yield curve changes.
- Generate curve transformations and derived variables.

Expected components:

- `construction.py`: Yield curve construction.
- `interpolation.py`: Maturity interpolation.
- `transformations.py`: Changes, spreads and derived features.

### 3.3. PCA Module (`pca/`)

Responsible for extracting the main sources of variation in yield curves.

Main responsibilities:

- Build the input matrix for PCA.
- Estimate principal components.
- Calculate explained variance.
- Extract factor scores and loadings.
- Reconstruct yield curve movements.
- Evaluate factor stability and model performance.

Expected components:

- `model.py`: PCA model interface.
- `decomposition.py`: Principal component calculations.
- `diagnostics.py`: Model diagnostics and evaluation.

### 3.4. Risk Module (`risk/`)

Responsible for analyzing interest rate risk using the yield curve and PCA factors.

Main responsibilities:

- Measure sensitivity to changes in interest rates.
- Calculate exposure to principal components.
- Estimate Value at Risk (VaR).
- Analyze factor-based risk contributions.
- Study historical and hypothetical scenarios.

Expected components:

- `sensitivity.py`: Interest rate sensitivities.
- `var.py`: Value at Risk calculations.
- `factor_risk.py`: PCA factor risk analysis.

### 3.5. Signals Module (`signals/`)

Responsible for generating quantitative trading signals.

Main responsibilities:

- Analyze PCA factor dynamics.
- Calculate statistical indicators.
- Develop forecasting models.
- Generate trading signals.
- Convert factor information into investment decisions.

Expected components:

- `indicators.py`: Quantitative indicators.
- `forecasting.py`: Factor forecasting models.
- `generation.py`: Trading signal generation.

### 3.6. Backtesting Module (`backtest/`)

Responsible for evaluating trading strategies using historical data.

Main responsibilities:

- Define portfolio positions.
- Simulate historical trading decisions.
- Model transaction costs.
- Account for execution assumptions.
- Calculate portfolio returns.
- Evaluate risk-adjusted performance.

Expected components:

- `portfolio.py`: Portfolio construction.
- `execution.py`: Trade execution assumptions.
- `costs.py`: Transaction costs.
- `performance.py`: Performance metrics.

### 3.7. Visualization Module (`viz/`)

Responsible for creating visual representations of the project's results.

Main responsibilities:

- Plot historical yield curves.
- Visualize yield curve movements.
- Display PCA loadings and explained variance.
- Analyze factor dynamics.
- Visualize risk metrics and backtesting results.

Expected components:

- `curves.py`: Yield curve visualizations.
- `pca.py`: PCA visualizations.
- `performance.py`: Strategy performance visualizations.

### 3.8. Utilities Module (`utils/`)

Contains shared auxiliary functions that do not belong to a specific business module.

Examples:

- Date handling.
- Common validation utilities.
- Shared mathematical functions.
- Logging configuration.

## 4. Supporting Directories

### `configs/`

Contains YAML configuration files controlling the project's parameters.

### `data/`

Stores datasets at different processing stages:

- `raw/`: Original downloaded data.
- `interim/`: Cleaned and intermediate datasets.
- `processed/`: Final datasets ready for analysis and modeling.

### `notebooks/`

Contains exploratory analyses, experiments and research workflows.

Notebooks should use the functions implemented in `src/pca_ytm/` rather than duplicating the core project logic.

### `reports/`

Contains generated research outputs, figures and reports.

### `tests/`

Contains automated tests organized according to the main project modules.

### `docs/`

Contains technical documentation, methodological explanations and architectural decisions.

## 5. Module Dependencies

The intended dependency direction is:

- `data` provides validated datasets to `curve`.
- `curve` provides yield curve matrices and transformations to `pca`.
- `pca` provides factor information to `risk` and `signals`.
- `risk` and `signals` provide analytical outputs to the research and trading workflows.
- `backtest` consumes trading signals and market data.
- `viz` consumes outputs from all modules.
- `utils` provides shared auxiliary functionality.

The `viz` module must not be required for core calculations.

The backtesting engine must not depend on notebook-specific code.

## 6. Development Strategy

Development will follow an incremental approach:

1. Data acquisition and validation.
2. Yield curve construction.
3. PCA implementation and diagnostics.
4. Risk analysis.
5. Signal generation.
6. Backtesting.
7. Final evaluation and reporting.

Each stage must be validated before proceeding to the next one.