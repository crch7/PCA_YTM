"""Interest rate risk, exact NSS pricing, and dynamic PCA/ROBPCA butterfly hedging."""

from pca_ytm.risk.hedging import (
    compute_rolling_butterfly_weights,
    evaluate_ex_post_factor_exposures,
    solve_pc1_pc2_neutral_wings,
)
from pca_ytm.risk.pricing import (
    decompose_financed_leg_pnl,
    evaluate_curve_at_maturity_pct,
    evaluate_nss_spot_rate_pct,
    get_tenor_years_array,
    notional_from_dv01_budget,
    zcb_dv01_from_yield_pct,
    zcb_price_from_yield_pct,
)

__all__ = [
    "compute_rolling_butterfly_weights",
    "decompose_financed_leg_pnl",
    "evaluate_curve_at_maturity_pct",
    "evaluate_ex_post_factor_exposures",
    "evaluate_nss_spot_rate_pct",
    "get_tenor_years_array",
    "notional_from_dv01_budget",
    "solve_pc1_pc2_neutral_wings",
    "zcb_dv01_from_yield_pct",
    "zcb_price_from_yield_pct",
]
