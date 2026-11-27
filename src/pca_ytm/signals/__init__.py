"""Quantitative trading signals: Ornstein-Uhlenbeck fitting and robust butterfly Z-scores."""

from pca_ytm.signals.butterfly_signal import build_butterfly_signals
from pca_ytm.signals.ou import compute_ewma_volatility, fit_ou_ar1_kendall

__all__ = [
    "build_butterfly_signals",
    "compute_ewma_volatility",
    "fit_ou_ar1_kendall",
]
