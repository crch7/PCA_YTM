# Methodology

## 1. Research Objective

The main objective of PCA_YTM is to investigate the dynamics of European interest rate yield curves and identify the main factors driving their movements.

The research will initially focus on historical yield curves published by the European Central Bank (ECB), covering maturities from 3 months to 30 years.

The project will subsequently explore the use of extracted principal components in interest rate risk management and systematic trading strategies.

## 2. Data Source

The initial data source will be the ECB yield curve database.

The primary dataset will aim to contain:

- Historical observations.
- Daily frequency.
- Euro area yield curves.
- Maturities ranging from 3 months to 30 years.
- Zero-coupon spot interest rates.

The initial reference universe will be the AAA-rated euro area government bond curve.

The all-rated euro area curve may be incorporated as a secondary dataset.

The exact ECB series identifiers, available observation dates and maturity definitions must be verified before implementation.

## 3. Data Preprocessing

Before conducting statistical analysis, the raw data will undergo the following steps:

1. Date validation and ordering.
2. Duplicate observation detection.
3. Missing value analysis.
4. Maturity consistency checks.
5. Interest rate unit normalization.
6. Alignment of observations across maturities.

All transformations must be documented and reproducible.

Interpolation should only be applied when necessary and must be justified by the characteristics of the original data.

## 4. Yield Curve Representation

Let:

\[
y_t(\tau)
\]

denote the zero-coupon spot interest rate observed at date \(t\) for maturity \(\tau\).

Each daily yield curve will be represented as a vector:

\[
Y_t =
\begin{bmatrix}
y_t(\tau_1)&
y_t(\tau_2)&
\cdots&
y_t(\tau_n)
\end{bmatrix}
\]

The maturity grid will cover the interval from 3 months to 30 years.

The final maturity grid will depend on the available ECB series and the selected interpolation methodology.

## 5. Principal Component Analysis

PCA will be used to identify the main sources of variation in the yield curve.

Two complementary approaches will be investigated.

### 5.1. PCA on Yield Curve Levels

The first approach applies PCA to the historical yield curve levels.

The input matrix is:

\[
X_{t,\tau}=y_t(\tau)
\]

This analysis identifies the main patterns of variation in the level and shape of the yield curve.

### 5.2. PCA on Yield Curve Changes

The second approach applies PCA to changes in interest rates.

Daily changes are defined as:

\[
\Delta y_t(\tau)=y_t(\tau)-y_{t-1}(\tau)
\]

This approach focuses on the factors explaining daily yield curve movements.

The covariance matrix of yield changes will be used as the initial PCA specification.

A correlation-based PCA will also be evaluated as a robustness analysis.

### 5.3. Principal Components

The PCA decomposition will provide:

- Eigenvalues.
- Explained variance ratios.
- Principal component loadings.
- Factor scores.
- Cumulative explained variance.

The first three components will receive particular attention.

Their economic interpretation will investigate the traditional interest rate factors:

- Level.
- Slope.
- Curvature.

These interpretations are hypotheses to be evaluated empirically, not assumptions imposed on the model.

## 6. PCA Evaluation

The following diagnostics will be considered:

- Explained variance.
- Cumulative explained variance.
- Eigenvalue structure.
- Component loading profiles.
- Reconstruction errors.
- Factor stability over time.
- Sensitivity to the selected maturity grid.
- Sensitivity to the estimation window.

Rolling and expanding estimation windows will be considered to evaluate temporal stability.

## 7. Risk Analysis

The PCA factors will be used to investigate interest rate risk.

Potential analyses include:

- Exposure to principal components.
- Factor-based sensitivity analysis.
- Historical volatility.
- Value at Risk (VaR).
- Scenario analysis.
- Risk contribution by factor.

Where applicable, instrument-specific measures such as DV01 and key rate durations will be incorporated.

## 8. Trading Research

The project will investigate whether PCA factor dynamics contain information that can be used to generate systematic trading signals.

Potential research directions include:

- Mean reversion in yield curve factors.
- Momentum in factor movements.
- Relative value strategies.
- Factor forecasting.
- Yield curve spread strategies.

The distinction between statistical signals and executable trading positions must be maintained.

## 9. Backtesting

Trading strategies will be evaluated using historical simulations.

The backtesting framework must account for:

- Chronological data ordering.
- Historical information availability.
- Transaction costs.
- Execution assumptions.
- Portfolio returns.
- Risk-adjusted performance.
- Drawdowns.
- Turnover.

All model estimation and parameter selection must avoid look-ahead bias.

Where forecasting or parameter optimization is performed, training and testing periods must be separated chronologically.

## 10. Research Limitations

The research must explicitly consider:

- ECB methodology changes.
- Missing or revised observations.
- Changes in market regimes.
- Potential instability of PCA factors.
- Differences between yield curve movements and tradable instrument returns.
- Transaction costs and execution constraints.
- Model overfitting.

The project will distinguish statistical explanatory power from actual economic and trading value.