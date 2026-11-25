# Project Decisions

This document records the main architectural, technical and methodological decisions made during the development of PCA_YTM.

Decisions may be updated as the project evolves. Changes to important decisions should include their rationale.

## Decision 001 — Project Architecture

**Status:** Accepted

**Decision:**

Use a modular Python package with a `src/` layout.

The project will separate data acquisition, yield curve construction, PCA, risk analysis, signal generation, backtesting and visualization.

**Rationale:**

This structure improves maintainability, testing and collaboration.

## Decision 002 — Python Environment Management

**Status:** Accepted

**Decision:**

Use Python 3.14.3 and `uv` for environment and dependency management.

**Rationale:**

`uv` provides reproducible dependency resolution through `uv.lock` and simplifies environment setup across different computers.

## Decision 003 — Initial Data Source

**Status:** Accepted

**Decision:**

Use the European Central Bank (ECB) as the initial source of historical yield curve data.

**Rationale:**

The ECB provides official euro area yield curve information suitable for studying European interest rate dynamics.

## Decision 004 — Initial Yield Curve Universe

**Status:** Provisional

**Decision:**

Use the AAA-rated euro area government bond yield curve as the primary reference.

The all-rated curve may be incorporated as a secondary dataset.

**Rationale:**

Starting with a consistent reference universe simplifies the initial analysis.

## Decision 005 — Interest Rate Representation

**Status:** Provisional

**Decision:**

Use zero-coupon spot interest rates as the primary yield curve representation.

**Rationale:**

Spot rates provide a consistent maturity structure for analyzing the term structure of interest rates.

## Decision 006 — Maturity Range

**Status:** Accepted as target

**Decision:**

Target a maturity range from 3 months to 30 years.

The final maturity grid will depend on the availability and consistency of the selected ECB observations.

## Decision 007 — PCA Methodology

**Status:** Provisional

**Decision:**

Conduct PCA on both yield curve levels and daily yield changes.

Use the covariance matrix of yield changes as the initial specification.

Evaluate correlation-based PCA as a robustness exercise.

**Rationale:**

The two approaches provide complementary information about the structure and dynamics of yield curves.

## Decision 008 — Trading Research

**Status:** Planned

**Decision:**

Investigate systematic trading strategies based on yield curve factors and their dynamics.

Potential instruments include European government bond futures and interest rate derivatives.

**Rationale:**

The objective is to explore the economic and practical value of PCA factors beyond statistical decomposition.

## Decision 009 — Backtesting

**Status:** Planned

**Decision:**

Develop a historical backtesting framework with explicit assumptions for execution, transaction costs and portfolio performance.

**Rationale:**

Trading strategies must be evaluated using realistic assumptions and without look-ahead bias.

## Decision 010 — Reproducibility

**Status:** Accepted

**Decision:**

Use configuration files, version-controlled source code, documented transformations and automated tests.

Large raw and processed datasets will not be committed to Git by default.

**Rationale:**

The project should be reproducible across different computers and development environments.

## Decision 011 — Butterfly Relative Value Strategy (`2Y–5Y–10Y`) & Future Roadmap

**Status:** Accepted

**Decision:**

Implement Section 7 as a controlled three-way comparison (`Naive 50/50 DV01`, `Classic PCA`, `ROBPCA` with `k=3` subspace consistency and `(SD, OD)` ablation) over the `2Y–5Y–10Y` butterfly, using `W_PCA = W_OU = 252`, `W_z = 63` (robust `MAD_63`), exact continuous-compounding NSS pricing, spliced `EONIA`/`€STR` (`ACT/360`) repo financing, conservative `max(EWMA, Std_63)` sizing, a `5%` DV01 no-rebalance band, and `execution_delay = 1`.

**Empirical Findings & Next Steps:**

- Dynamic PCA/ROBPCA hedging cuts `PC1+PC2` variance leakage from `13.71%` (`Naive`) down to `2.80%` (`Classic PCA`) and `7.43%` (`ROBPCA`), and `ROBPCA (No Veto)` doubles gross PnL (`+8,166 EUR` vs. `+3,821 EUR`).
- However, NSS smoothing, discrete ROBPCA subset turnover (`182` rebalances), and the counterproductive *Bad Leverage* veto (`+1,827 EUR` foregone) keep net returns below zero at `c = 0.15 bps` (`breakeven c* = 0.0908 bps`).
- **Next steps:** integrate real-time / unsmoothed market data feeds (Eurex futures, `€STR` swaps, or MTS bond quotes) to capture real microstructural edge, suppress intra-trade ROBPCA rebalancing turnover, and use `OD` dislocations as opportunistic triggers rather than vetoes.