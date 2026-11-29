"""Visualization utilities for PCA_YTM."""

from pca_ytm.viz.curves import (
    plot_anomaly_overview,
    plot_extreme_curve_case_studies,
    plot_regime_mean_curves,
    plot_spreads_and_butterflies,
    plot_yield_curve_heatmap,
    plot_yield_history_with_regimes,
)
from pca_ytm.viz.pca import (
    plot_classic_vs_robust_loadings,
    plot_correlation_matrix_by_regime,
    plot_correlation_overview_and_decay,
    plot_factor_scores_history,
    plot_loadings_comparison,
    plot_reconstruction_rmse_by_tenor,
    plot_robpca_outlier_map,
    plot_rolling_pca_stability,
    plot_scree_and_cumulative_variance,
    plot_stress_periods_comparison,
)
from pca_ytm.viz.strategy import (
    plot_dynamic_weights_and_factor_leakage,
    plot_equity_curves_and_drawdowns,
    plot_pnl_attribution_and_cost_sensitivity,
    plot_signal_and_bad_leverage_veto,
    plot_v1_vs_v2_comparison,
    plot_walk_forward_results,
    plot_wfo_trading_activity,
)

__all__ = [
    "plot_anomaly_overview",
    "plot_classic_vs_robust_loadings",
    "plot_correlation_matrix_by_regime",
    "plot_correlation_overview_and_decay",
    "plot_dynamic_weights_and_factor_leakage",
    "plot_equity_curves_and_drawdowns",
    "plot_extreme_curve_case_studies",
    "plot_factor_scores_history",
    "plot_loadings_comparison",
    "plot_pnl_attribution_and_cost_sensitivity",
    "plot_reconstruction_rmse_by_tenor",
    "plot_regime_mean_curves",
    "plot_robpca_outlier_map",
    "plot_rolling_pca_stability",
    "plot_scree_and_cumulative_variance",
    "plot_signal_and_bad_leverage_veto",
    "plot_spreads_and_butterflies",
    "plot_stress_periods_comparison",
    "plot_v1_vs_v2_comparison",
    "plot_walk_forward_results",
    "plot_wfo_trading_activity",
    "plot_yield_curve_heatmap",
    "plot_yield_history_with_regimes",
]
