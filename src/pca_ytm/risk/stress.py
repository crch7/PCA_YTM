"""Escenarios de estrés basados en PCA e históricos, y estrés inverso."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["pca_factor_scenarios", "historical_scenarios", "reverse_stress"]


def pca_factor_scenarios(V: np.ndarray, sigma: np.ndarray, portfolio: np.ndarray, tenors: list[str],
                         shocks: tuple[float, ...] = (-3, -2, 2, 3)) -> tuple[pd.DataFrame, pd.Series]:
    """Shock de s desviaciones típicas en un solo factor: dy = s * sigma_k * v_k (en bps).

    Devuelve las curvas de shock (filas = escenarios) y el P&L (EUR) = -d . dy de la cartera.
    """
    names = ["Nivel (PC1)", "Pendiente (PC2)", "Curvatura (PC3)"]
    rows, idx = [], []
    for k in range(min(V.shape[1], 3)):
        for s in shocks:
            rows.append(s * sigma[k] * V[:, k])
            idx.append(f"{names[k]} {s:+g}σ")
    curves = pd.DataFrame(rows, index=idx, columns=tenors)
    return curves, pd.Series(-(curves.to_numpy() @ portfolio), index=idx, name="P&L_EUR")


def historical_scenarios(df_changes: pd.DataFrame, portfolio: pd.Series,
                         windows: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Reproduce movimientos históricos acumulados de la curva sobre la cartera actual."""
    d = portfolio.reindex(df_changes.columns).fillna(0.0)
    rows = {}
    for name, (a, b) in windows.items():
        w = df_changes.loc[a:b]
        cum = w.sum()
        daily = -(w @ d)
        rows[name] = {"Desplaz. medio (bps)": float(cum.mean()), "Pendiente 10Y-2Y (bps)":
                      float(cum.get("10Y", np.nan) - cum.get("2Y", np.nan)),
                      "P&L acumulado (EUR)": float(-(cum @ d)), "Peor día (EUR)": float(daily.min())}
    return pd.DataFrame(rows).T


def reverse_stress(V: np.ndarray, sigma: np.ndarray, portfolio: np.ndarray,
                   loss_target: float) -> pd.DataFrame:
    """Nº de σ de cada factor (por separado) necesarias para perder loss_target EUR."""
    E = portfolio @ V[:, :3]
    out = {}
    for k, name in enumerate(["Nivel (PC1)", "Pendiente (PC2)", "Curvatura (PC3)"]):
        denom = abs(E[k]) * sigma[k]
        out[name] = {"Exposición E_k (EUR/bp·σ)": E[k], "σ-shocks hasta la pérdida": loss_target / denom if denom > 0 else np.inf}
    return pd.DataFrame(out).T
