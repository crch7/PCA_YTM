"""Gestión dinámica del riesgo (*risk targeting*) con un modelo de VaR/volatilidad PCA.

Se escala una cartera base de DV01 d con s_tau = min(cap, sigma_obj / sigma_hat_tau),
donde sigma_hat_tau es la volatilidad prevista (con datos hasta tau-1) por un modelo de
rolling_risk_forecasts. P&L gestionado = -s_tau L_tau; coste = half_spread x |Delta s| x sum|d|.
Referencia: Moreira y Muir (2017), carteras gestionadas por volatilidad.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["risk_targeting_backtest", "risk_summary"]


def risk_targeting_backtest(loss: pd.Series, sigma_hat: pd.Series, gross_dv01: float,
                            target_daily_vol: float, cap: float = 3.0,
                            half_spread_bps: float = 0.15) -> pd.DataFrame:
    """Devuelve columnas: scale, pnl_managed, pnl_static (misma exposición media), cost."""
    ok = sigma_hat.notna() & (sigma_hat > 0)
    s = (target_daily_vol / sigma_hat).clip(upper=cap).where(ok, 0.0)
    cost = half_spread_bps * gross_dv01 * s.diff().abs().fillna(0.0)
    managed = -s * loss - cost
    static = -s[ok].mean() * loss
    return pd.DataFrame({"scale": s, "pnl_managed": managed, "pnl_static": static, "cost": cost})


def risk_summary(pnl: pd.Series, target_daily_vol: float | None = None) -> pd.Series:
    """Métricas de riesgo realizado de una serie de P&L diario (EUR)."""
    p = pnl.dropna()
    eq = p.cumsum()
    vol63 = p.rolling(63).std().dropna()
    loss = -p
    out = {
        "Vol_anual_EUR": p.std(ddof=1) * np.sqrt(252),
        "Vol_de_vol (CV vol 63d)": vol63.std() / vol63.mean(),
        "Peor_día_EUR": float(loss.max()),
        "ES95_EUR": float(loss[loss >= np.quantile(loss, 0.95)].mean()),
        "Curtosis_exceso": float(p.kurt()),
        "MaxDD_EUR": float((eq - eq.cummax()).min()),
        "P&L_total_EUR": float(p.sum()),
    }
    if target_daily_vol:
        out["Vol realizada / objetivo"] = p.std(ddof=1) / target_daily_vol
    return pd.Series(out)
