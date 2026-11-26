"""Backtesting engine, PnL attribution, walk-forward optimization, and cost sensitivity."""

from pca_ytm.backtest.engine import BacktestResult, run_butterfly_backtest
from pca_ytm.backtest.performance import (
    build_strategy_comparison_table,
    build_train_test_comparison_table,
    compute_performance_metrics,
    evaluate_veto_ablation,
    run_cost_sensitivity_analysis,
    summarize_exit_reasons,
)
from pca_ytm.backtest.walk_forward import (
    WalkForwardResult,
    build_wfo_comparison_table,
    run_rolling_walk_forward,
)

__all__ = [
    "BacktestResult",
    "WalkForwardResult",
    "build_strategy_comparison_table",
    "build_train_test_comparison_table",
    "build_wfo_comparison_table",
    "compute_performance_metrics",
    "evaluate_veto_ablation",
    "run_butterfly_backtest",
    "run_cost_sensitivity_analysis",
    "run_rolling_walk_forward",
    "summarize_exit_reasons",
]
