"""Principal Component Analysis module for European yield curves."""

from pca_ytm.pca.decomposition import (
    PCAResult,
    align_loading_signs,
    fit_pca,
    reconstruct_from_pca,
)
from pca_ytm.pca.diagnostics import (
    build_regime_similarity_table,
    build_variance_comparison_table,
    compute_cross_regime_reconstruction_error,
    compute_factor_proxy_correlations,
    compute_loading_similarity,
    compute_reconstruction_metrics,
)
from pca_ytm.pca.model import YieldCurvePCA
from pca_ytm.pca.robust import (
    build_classic_vs_robust_summary,
    compute_robpca_outlier_map,
    compute_rolling_pca_stability,
    evaluate_stress_periods_pca,
    extract_ex_stress_sample,
    fit_robust_pca,
)

__all__ = [
    "PCAResult",
    "YieldCurvePCA",
    "align_loading_signs",
    "build_classic_vs_robust_summary",
    "build_regime_similarity_table",
    "build_variance_comparison_table",
    "compute_cross_regime_reconstruction_error",
    "compute_factor_proxy_correlations",
    "compute_loading_similarity",
    "compute_reconstruction_metrics",
    "compute_robpca_outlier_map",
    "compute_rolling_pca_stability",
    "evaluate_stress_periods_pca",
    "extract_ex_stress_sample",
    "fit_pca",
    "fit_robust_pca",
    "reconstruct_from_pca",
]
