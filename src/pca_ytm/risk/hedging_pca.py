"""Cobertura (*hedging*) de carteras de tipos con PCA frente a DV01 y mínima varianza.

Una cartera con DV01 d tiene exposición E_k = d . v_k al factor k. Cubrir con DV01 h
sobre m instrumentos anula la exposición a los K primeros factores resolviendo

    A h = -E,    A[k, j] = v_k[j] = loading del instrumento j en el factor k  (K x m).

- dv01  : un instrumento (10Y), anula la suma de DV01 (solo desplazamientos paralelos).
- pca1  : un instrumento, anula la exposición a PC1 (cargas en lugar de DV01 igual).
- pca2  : dos instrumentos (2Y, 10Y), anula PC1 y PC2.
- pca3  : tres instrumentos (2Y, 10Y, 30Y), anula PC1, PC2 y PC3.
- minvar: mismos instrumentos que pca3, h = -S_HH^{-1} Cov(x_H, L) (regresión, sin PCA).
- pca3r : como pca3 pero **regularizado** (ridge): minimiza ||A h + E||^2 + lam ||h||^2.
- pca3w : PCA-3 regularizado con **4 instrumentos** (2Y, 5Y, 10Y, 30Y; más instrumentos que factores).
- minvarw: mínima varianza con los mismos 4 instrumentos que pca3w (comparación justa).
- none  : sin cobertura.

Todo se estima con datos hasta t y se aplica los días siguientes (recalibración cada
refit_every sesiones). P&L = -(d + h) . dy; coste = half_spread (bps) x sum|Delta h|.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pca_ytm.risk.pca_utils import pca_loadings as _pca_loadings

__all__ = ["HEDGE_SETS", "HEDGE_K", "HEDGE_RIDGE", "HedgeResult", "walk_forward_hedge", "hedging_summary"]

HEDGE_SETS = {
    "none": (),
    "dv01": ("10Y",),
    "pca1": ("10Y",),
    "pca2": ("2Y", "10Y"),
    "pca3": ("2Y", "10Y", "30Y"),
    "minvar": ("2Y", "10Y", "30Y"),
    "pca3r": ("2Y", "10Y", "30Y"),
    "pca3w": ("2Y", "5Y", "10Y", "30Y"),
    "minvarw": ("2Y", "5Y", "10Y", "30Y"),
}
# nº de factores que se anulan (por defecto = nº de instrumentos)
HEDGE_K = {"pca1": 1, "pca2": 2, "pca3": 3, "pca3r": 3, "pca3w": 3}
# ridge relativo: lam = HEDGE_RIDGE[m] * tr(A'A)/m  (0 = solución exacta por mínimos cuadrados)
HEDGE_RIDGE = {"pca3r": 0.10, "pca3w": 0.10}


@dataclass
class HedgeResult:
    method: str
    pnl_unhedged: pd.Series      # EUR/día
    pnl_hedged: pd.Series        # EUR/día, neto de costes
    cost: pd.Series
    hedge_dv01: pd.DataFrame     # DV01 de cobertura mantenido cada día (fechas x vencimientos)
    cond: pd.Series              # nº de condición de A (estabilidad del sistema) por fecha


def _solve_pca_hedge(E: np.ndarray, V: np.ndarray, hidx: list[int], k: int,
                     ridge_rel: float = 0.0) -> tuple[np.ndarray, float]:
    """Resuelve A h = -E[:k] (A: k x m). ridge_rel > 0 penaliza ||h||^2 (estabiliza A mal condicionada)."""
    A = V[hidx, :k].T                                  # (k, m)
    cond = float(np.linalg.cond(A))
    if ridge_rel > 0:
        lam = ridge_rel * float(np.trace(A.T @ A)) / A.shape[1]
        h = -np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ E[:k])
    else:
        h, *_ = np.linalg.lstsq(A, -E[:k], rcond=None)
    return h, cond


def walk_forward_hedge(
    df_changes: pd.DataFrame,
    portfolio: pd.Series,
    method: str,
    window: int = 504,
    refit_every: int = 21,
    half_spread_bps: float = 0.15,
    hedge_sets: dict[str, tuple[str, ...]] | None = None,
    ridge: float = 1e-8,
) -> HedgeResult:
    """Cobertura dinámica sin *look-ahead* de la cartera portfolio (DV01 por vencimiento)."""
    sets = {**HEDGE_SETS, **(hedge_sets or {})}
    if method not in sets:
        raise ValueError(f"método desconocido: {method!r}")
    data = df_changes.dropna()
    tenors = list(data.columns)
    X = data.to_numpy(dtype=float)
    T, n = X.shape
    d = portfolio.reindex(tenors).fillna(0.0).to_numpy(dtype=float)
    H = sets[method]
    hidx = [tenors.index(t) for t in H]
    K = len(H)
    kf = HEDGE_K.get(method, K)                    # nº de factores a cubrir

    H_hold = np.zeros((T, n))
    cond = np.full(T, np.nan)
    V_prev, h_prev = None, np.zeros(n)
    first = window
    for t_r in range(first, T - 1, refit_every):
        h_full = np.zeros(n)
        c = np.nan
        if method != "none":
            W = X[t_r - window + 1: t_r + 1]
            if method == "dv01":
                h_full[hidx[0]] = -d.sum()
            elif method.startswith("pca"):
                _, V = _pca_loadings(W, max(kf, 3), V_prev)
                V_prev = V
                E = d @ V
                h, c = _solve_pca_hedge(E, V, hidx, kf, HEDGE_RIDGE.get(method, 0.0))
                h_full[hidx] = h
            elif method.startswith("minvar"):
                S = (W.T @ W) / window
                SHH = S[np.ix_(hidx, hidx)] + ridge * np.eye(K)
                cov_HL = S[hidx] @ d                                   # Cov(x_H, L), L = d.x
                h_full[hidx] = -np.linalg.solve(SHH, cov_HL)
                c = float(np.linalg.cond(SHH))
        t_end = min(t_r + refit_every - 1, T - 2)
        H_hold[t_r + 1: t_end + 2] = h_full                      # se mantiene desde t_r+1
        cond[t_r + 1: t_end + 2] = c
        h_prev = h_full

    start = first + 1
    dy = X[start:]
    Hh = H_hold[start:]
    pnl_u = -(dy @ d)
    pnl_h_gross = -((d[None, :] + Hh) * dy).sum(axis=1)
    turnover = np.abs(np.diff(np.vstack([np.zeros((1, n)), Hh]), axis=0)).sum(axis=1)
    turnover[0] = 0.0  # la posición inicial no se cuenta como rotación
    cost = half_spread_bps * turnover
    idx = data.index[start:]
    return HedgeResult(
        method=method,
        pnl_unhedged=pd.Series(pnl_u, index=idx),
        pnl_hedged=pd.Series(pnl_h_gross - cost, index=idx),
        cost=pd.Series(cost, index=idx),
        hedge_dv01=pd.DataFrame(Hh, index=idx, columns=tenors),
        cond=pd.Series(cond[start:], index=idx),
    )


def _max_dd(pnl: pd.Series) -> float:
    eq = pnl.cumsum()
    return float((eq - eq.cummax()).min())


def hedging_summary(results: dict[str, HedgeResult], oos_start: str | None = None,
                    periods: dict[str, tuple[str, str]] | None = None) -> pd.DataFrame:
    """Efectividad de cobertura y riesgo residual por método (periodo fuera de muestra)."""
    base = next(iter(results.values()))
    sl = slice(oos_start, None) if oos_start else slice(None)
    var_u = base.pnl_unhedged.loc[sl].var(ddof=1)
    rows = {}
    for name, r in results.items():
        h = r.pnl_hedged.loc[sl]
        loss = -h
        row = {
            "Vol_diaria_EUR": h.std(ddof=1),
            "Efectividad_%": 100 * (1 - h.var(ddof=1) / var_u),
            "VaR99_EUR": float(np.quantile(loss, 0.99)),
            "ES97.5_EUR": float(loss[loss >= np.quantile(loss, 0.975)].mean()),
            "Peor_día_EUR": float(loss.max()),
            "MaxDD_EUR": _max_dd(h),
            "Coste_total_EUR": float(r.cost.loc[sl].sum()),
            "Rotación_DV01": float(r.hedge_dv01.loc[sl].diff().abs().sum().sum()),
            "Cond_mediana": float(r.cond.loc[sl].median()),
            "Cond_máx": float(r.cond.loc[sl].max()),
            "DV01_cob_máx": float(r.hedge_dv01.loc[sl].abs().sum(axis=1).max()),
        }
        if periods:
            for pname, (a, b) in periods.items():
                u = base.pnl_unhedged.loc[a:b].var(ddof=1)
                row[f"Efect._{pname}_%"] = 100 * (1 - r.pnl_hedged.loc[a:b].var(ddof=1) / u)
        rows[name] = row
    return pd.DataFrame(rows).T
