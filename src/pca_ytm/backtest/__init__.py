"""Backtesting engine, PnL attribution, and transaction cost sensitivity analysis."""

from pca_ytm.backtest.engine import BacktestResult, run_butterfly_backtest
from pca_ytm.backtest.performance import (
    build_strategy_comparison_table,
    compute_performance_metrics,
    evaluate_veto_ablation,
    run_cost_sensitivity_analysis,
)

__all__ = [
    "BacktestResult",
    "build_strategy_comparison_table",
    "compute_performance_metrics",
    "evaluate_veto_ablation",
    "run_butterfly_backtest",
    "run_cost_sensitivity_analysis",
]
