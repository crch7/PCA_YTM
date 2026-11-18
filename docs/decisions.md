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