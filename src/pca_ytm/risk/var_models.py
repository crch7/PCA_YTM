"""Modelos de riesgo de mercado (VaR / ES a 1 día) para carteras de tipos de interés.

Convenciones
------------
- df_changes: variaciones diarias de los tipos spot en **bps** (fechas x vencimientos).
- Una cartera es un vector de **DV01** d (EUR/bp) por vencimiento. d_i > 0 es largo
  del bono (gana si el tipo baja). Pérdida del día: L_t = d . dy_t (positiva = pérdida).
- Todas las previsiones del día tau usan solo información hasta tau - 1.
  El índice de los resultados es la fecha tau de la pérdida realizada.

Modelos (cada uno predice VaR_alpha y ES_alpha de L_tau)
-----------------------------------------------------------
duration       Solo desplazamiento paralelo: sigma = |sum d| * sigma(media de dy). Gaussiano.
hist_sim       Simulación histórica de los últimos window días con la cartera actual.
cov_sample     sigma^2 = d' S d, S = segundo momento muestral (media cero) de window días.
cov_ewma       Igual con S_t EWMA (RiskMetrics, ewma_lambda).
pca3_sample    sigma^2 = sum_k lambda_k (d.v_k)^2: covarianza truncada a K factores, muestral.
pca3_ewma      Varianzas de los factores por EWMA: sigma_k,t^2 = v_k' S_t v_k.
pca3_ewma_idio pca3_ewma + varianza residual por vencimiento (lo que los K factores no explican).
pca3_ewma_fhs  Simulación histórica filtrada (Barone-Adesi et al., 1999): scores estandarizados
                   por su volatilidad EWMA y reescalados con la volatilidad de hoy; incluye el residuo.

Los modelos gaussianos usan media cero (habitual en riesgo a 1 día). El PCA (cargas y signos) se
recalibra cada refit_every sesiones con ventana móvil, como en la estrategia de Factor Timing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats

from pca_ytm.risk.pca_utils import pca_loadings as _pca_loadings

__all__ = [
    "MODELS",
    "MODEL_LABELS",
    "RiskForecasts",
    "make_test_portfolios",
    "make_random_portfolios",
    "make_diversified_portfolios",
    "rolling_risk_forecasts",
    "factor_risk_decomposition",
]

MODELS = (
    "duration",
    "hist_sim",
    "cov_sample",
    "cov_ewma",
    "pca3_sample",
    "pca3_ewma",
    "pca3_ewma_idio",
    "pca3_ewma_fhs",
)
MODEL_LABELS = {
    "duration": "Duración (paralelo)",
    "hist_sim": "Simulación histórica",
    "cov_sample": "Cov. completa muestral",
    "cov_ewma": "Cov. completa EWMA",
    "pca3_sample": "PCA-3 muestral",
    "pca3_ewma": "PCA-3 EWMA",
    "pca3_ewma_idio": "PCA-3 EWMA + residuo",
    "pca3_ewma_fhs": "PCA-3 EWMA + FHS",
}


@dataclass
class RiskForecasts:
    """VaR/ES previstos y pérdidas realizadas (índice = fecha de la pérdida)."""

    loss: pd.DataFrame                              # fechas x carteras, L_tau = d . dy_tau
    var: dict[tuple[str, float], pd.DataFrame] = field(default_factory=dict)    # (modelo, alpha)
    es: dict[tuple[str, float], pd.DataFrame] = field(default_factory=dict)
    scale: dict[str, pd.DataFrame] = field(default_factory=dict)                # desv. típica prevista
    alphas: tuple[float, ...] = (0.95, 0.99)
    models: tuple[str, ...] = MODELS
    portfolios: pd.DataFrame | None = None          # DV01 (carteras x vencimientos)


# ------------------------------------------------------------------ carteras ---
def make_test_portfolios(tenors: list[str], unit_dv01: float = 10_000.0) -> pd.DataFrame:
    """Carteras de prueba (filas) con DV01 en EUR/bp (columnas = vencimientos).

    Largo 10Y y escalera cargan sobre todo nivel; el empinador 2Y-10Y y la mariposa 2-5-10 son
    **DV01-neutrales**: un modelo de duración las ve como carteras sin riesgo.
    """
    need = {"2Y", "5Y", "10Y"}
    if not need <= set(tenors):
        raise ValueError(f"Faltan vencimientos {need - set(tenors)} en las columnas.")
    P = {}
    P["Largo 10Y"] = {"10Y": unit_dv01}
    ladder = [t for t in tenors if t not in ("3M", "6M")]
    P["Escalera 1Y-30Y"] = {t: unit_dv01 / len(ladder) for t in ladder}
    P["Empinador 2Y-10Y (DV01-neutral)"] = {"2Y": unit_dv01, "10Y": -unit_dv01}
    P["Mariposa 2-5-10 (DV01-neutral)"] = {"2Y": unit_dv01 / 2, "5Y": -unit_dv01, "10Y": unit_dv01 / 2}
    df = pd.DataFrame(0.0, index=list(P), columns=tenors)
    for name, legs in P.items():
        for t, v in legs.items():
            df.loc[name, t] = v
    return df


def _tenor_years(t: str) -> float:
    """'3M' -> 0.25, '10Y' -> 10."""
    return float(t[:-1]) / 12 if t.endswith("M") else float(t[:-1])


def make_diversified_portfolios(tenors: list[str], unit_dv01: float = 10_000.0) -> pd.DataFrame:
    """Carteras con posiciones en **todos** los vencimientos (3M-30Y), no solo 2-3 patas.

    - *Índice soberano*: largo en todos los plazos, DV01 creciente con el plazo (∝ raíz del vencimiento),
      como un índice de bonos ponderado por capitalización.
    - *Barbell 2Y+30Y vs 10Y*: largo en los extremos, corto en el centro (DV01-neutral; riesgo de curvatura).
    - *Empinador múltiple*: largo 1Y-2Y-3Y, corto 10Y-15Y-20Y-30Y (DV01-neutral; riesgo de pendiente).
    - *Mixta long/short*: posiciones largas y cortas repartidas por toda la curva (perfil fijo, no aleatorio).
    """
    need = {"1Y", "2Y", "3Y", "10Y", "15Y", "20Y", "30Y"}
    if not need <= set(tenors):
        raise ValueError(f"Faltan vencimientos {need - set(tenors)} en las columnas.")
    yrs = np.array([_tenor_years(t) for t in tenors])
    P = {}
    w = np.sqrt(yrs)
    P["Índice soberano (11 vencimientos)"] = dict(zip(tenors, unit_dv01 * w / w.sum()))
    P["Barbell 2Y+30Y vs 10Y (DV01-neutral)"] = {"2Y": unit_dv01 / 2, "30Y": unit_dv01 / 2, "10Y": -unit_dv01}
    P["Empinador múltiple 1-3Y vs 10-30Y (DV01-neutral)"] = {
        **{t: unit_dv01 / 3 for t in ("1Y", "2Y", "3Y")},
        **{t: -unit_dv01 / 4 for t in ("10Y", "15Y", "20Y", "30Y")},
    }
    mix = {"3M": 0.5, "6M": 0.5, "1Y": -1.0, "2Y": 1.0, "3Y": 0.5, "5Y": -1.5, "7Y": 1.0,
           "10Y": 1.5, "15Y": -1.0, "20Y": -0.5, "30Y": 1.0}
    gross = sum(abs(v) for t, v in mix.items() if t in tenors)
    P["Mixta long/short (11 vencimientos)"] = {t: unit_dv01 * v / gross for t, v in mix.items() if t in tenors}
    df = pd.DataFrame(0.0, index=list(P), columns=tenors)
    for name, legs in P.items():
        for t, v in legs.items():
            df.loc[name, t] = v
    return df


def make_random_portfolios(tenors: list[str], n: int = 100, unit_dv01: float = 10_000.0,
                           seed: int = 0) -> pd.DataFrame:
    """Carteras aleatorias (DV01 gaussiano por vencimiento, normalizadas a sum|d| = unit_dv01)."""
    rng = np.random.default_rng(seed)
    D = rng.standard_normal((n, len(tenors)))
    D = D / np.abs(D).sum(axis=1, keepdims=True) * unit_dv01
    return pd.DataFrame(D, index=[f"Aleatoria {i + 1}" for i in range(n)], columns=tenors)


# ------------------------------------------------------------- utilidades ---
def _ewma_cov_path(X: np.ndarray, lam: float, init: int = 250) -> np.ndarray:
    """S_t = lam S_{t-1} + (1-lam) x_t x_t' (media cero). S[t] usa datos hasta t inclusive."""
    T, n = X.shape
    S = np.empty((T, n, n))
    cur = (X[:init].T @ X[:init]) / init
    for t in range(T):
        if t >= init:
            cur = lam * cur + (1 - lam) * np.outer(X[t], X[t])
        S[t] = cur
    return S


def _rolling_second_moment(X: np.ndarray, window: int) -> np.ndarray:
    """M_t = (1/W) sum_{s=t-W+1}^{t} x_s x_s' para t >= W-1 (NaN antes)."""
    T, n = X.shape
    outer = np.einsum("ti,tj->tij", X, X)
    cs = np.cumsum(outer, axis=0)
    M = np.full((T, n, n), np.nan)
    M[window - 1] = cs[window - 1] / window
    M[window:] = (cs[window:] - cs[:-window]) / window
    return M


def _gauss_var_es(sigma: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    z = stats.norm.ppf(alpha)
    return z * sigma, sigma * stats.norm.pdf(z) / (1 - alpha)


def _empirical_var_es(sims: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """sims: (S, P) pérdidas simuladas -> VaR y ES por cartera."""
    v = np.quantile(sims, alpha, axis=0)
    tail = np.where(sims >= v, sims, np.nan)
    return v, np.nanmean(tail, axis=0)


# ------------------------------------------------------------ pronóstico ---
def rolling_risk_forecasts(
    df_changes: pd.DataFrame,
    portfolios: pd.DataFrame,
    models: tuple[str, ...] = MODELS,
    alphas: tuple[float, ...] = (0.95, 0.99),
    window: int = 504,
    refit_every: int = 21,
    n_components: int = 3,
    ewma_lambda: float = 0.94,
) -> RiskForecasts:
    """VaR/ES a 1 día de cada modelo y cartera, sin *look-ahead* (ver docstring del módulo)."""
    data = df_changes.dropna()
    tenors = list(data.columns)
    D = portfolios[tenors].to_numpy(dtype=float)          # (P, n)
    X = data.to_numpy(dtype=float)
    idx = data.index
    T, n = X.shape
    P, K = D.shape[0], n_components
    first = window  # primera fecha de información t0; la primera pérdida evaluada es t0 + 1
    if T <= first + 2:
        raise ValueError("Muestra insuficiente para la ventana elegida.")

    need_ewma = any(m.startswith("cov_ewma") or "ewma" in m for m in models)
    S_ewma = _ewma_cov_path(X, ewma_lambda) if need_ewma else None
    M_samp = _rolling_second_moment(X, window) if any(m in ("cov_sample", "pca3_sample") for m in models) else None
    L_all = X @ D.T                                        # (T, P) pérdida de cada día
    par = X.mean(axis=1)                                   # desplazamiento paralelo
    tau_idx = np.arange(first + 1, T)                      # fechas de pérdida evaluadas
    nt = len(tau_idx)

    var = {(m, a): np.full((nt, P), np.nan) for m in models for a in alphas}
    es = {(m, a): np.full((nt, P), np.nan) for m in models for a in alphas}
    sc = {m: np.full((nt, P), np.nan) for m in models}

    def put(m, rows, sigma=None, ve=None):
        """Guarda sigma (gaussiano) o (VaR, ES) por alpha en las filas rows."""
        if sigma is not None:
            sc[m][rows] = sigma
            for a in alphas:
                v, e = _gauss_var_es(sigma, a)
                var[(m, a)][rows], es[(m, a)][rows] = v, e

    # --- modelos que no dependen del PCA --------------------------------------------------
    if "duration" in models:
        tot = D.sum(axis=1)                                # (P,)
        cs2 = np.cumsum(np.r_[0.0, par**2])
        sig_par = np.sqrt((cs2[window:] - cs2[:-window]) / window)   # índice k -> t = window-1+k
        t_info = tau_idx - 1
        s = sig_par[t_info - (window - 1)]
        put("duration", np.arange(nt), np.abs(tot)[None, :] * s[:, None])

    if "hist_sim" in models:
        for a in alphas:
            for j0 in range(0, nt, 100):                   # por bloques de fechas (memoria)
                j1 = min(nt, j0 + 100)
                rows = np.arange(j0, j1)
                t_info = tau_idx[rows] - 1
                starts = t_info - window + 1
                sims = np.stack([L_all[s:s + window] for s in starts])        # (b, W, P)
                v = np.quantile(sims, a, axis=1)                              # (b, P)
                tail = np.where(sims >= v[:, None, :], sims, np.nan)
                var[("hist_sim", a)][rows] = v
                es[("hist_sim", a)][rows] = np.nanmean(tail, axis=1)
        # escala para el test de ES: desv. típica de la ventana
        sw = sliding_window_view(L_all, window, axis=0)                       # (T-W+1, P, W)
        sc["hist_sim"][:] = sw.std(axis=2)[tau_idx - 1 - (window - 1)]

    if "cov_sample" in models:
        t_info = tau_idx - 1
        sig2 = np.einsum("pi,tij,pj->tp", D, M_samp[t_info], D)
        put("cov_sample", np.arange(nt), np.sqrt(np.maximum(sig2, 0)))

    if "cov_ewma" in models:
        t_info = tau_idx - 1
        sig2 = np.einsum("pi,tij,pj->tp", D, S_ewma[t_info], D)
        put("cov_ewma", np.arange(nt), np.sqrt(np.maximum(sig2, 0)))

    # --- modelos con PCA: bloques de recalibración ----------------------------------------
    pca_models = [m for m in models if m.startswith("pca3")]
    if pca_models:
        V_prev = None
        t0s = np.arange(first, T - 1, refit_every)         # fechas de información de cada bloque
        for t_r in t0s:
            mu, V = _pca_loadings(X[t_r - window + 1: t_r + 1], K, V_prev)
            V_prev = V
            t_end = min(t_r + refit_every - 1, T - 2)
            t_info = np.arange(t_r, t_end + 1)
            rows = t_info + 1 - (first + 1)
            E = D @ V                                       # (P, K) exposición a cada factor

            if "pca3_sample" in pca_models:
                Mt = M_samp[t_info]                                            # (b, n, n)
                lam_k = np.einsum("ik,tij,jk->tk", V, Mt, V)                   # (b, K)
                put("pca3_sample", rows, np.sqrt(np.einsum("tk,pk->tp", lam_k, E**2)))

            if any(m in ("pca3_ewma", "pca3_ewma_idio", "pca3_ewma_fhs") for m in pca_models):
                St = S_ewma[t_info]
                sk2 = np.einsum("ik,tij,jk->tk", V, St, V)                     # (b, K)
                var_f = np.einsum("tk,pk->tp", sk2, E**2)
                if "pca3_ewma" in pca_models:
                    put("pca3_ewma", rows, np.sqrt(var_f))
                if "pca3_ewma_idio" in pca_models:
                    diag_S = np.einsum("tii->ti", St)                          # (b, n)
                    resid = np.maximum(diag_S - sk2 @ (V**2).T, 0.0)           # (b, n)
                    put("pca3_ewma_idio", rows, np.sqrt(var_f + resid @ (D**2).T))
                if "pca3_ewma_fhs" in pca_models:
                    Wd = X[t_r - window + 1: t_r + 1]                          # ventana (W, n)
                    F = Wd @ V                                                 # (W, K)
                    Rm = Wd - F @ V.T                                          # residuo (W, n)
                    sig_hist = np.sqrt(np.einsum("ik,sij,jk->sk", V, S_ewma[t_r - window: t_r], V))
                    Z = F / sig_hist                                           # scores estandarizados
                    Rd = Rm @ D.T                                              # (W, P)
                    for b, row in enumerate(rows):
                        w = E * np.sqrt(sk2[b])[None, :]                       # (P, K)
                        sims = Z @ w.T + Rd                                    # (W, P)
                        sc["pca3_ewma_fhs"][row] = sims.std(axis=0)
                        for a in alphas:
                            v, e_ = _empirical_var_es(sims, a)
                            var[("pca3_ewma_fhs", a)][row], es[("pca3_ewma_fhs", a)][row] = v, e_

    dates = idx[tau_idx]
    cols = list(portfolios.index)
    mk = lambda a: pd.DataFrame(a, index=dates, columns=cols)
    return RiskForecasts(
        loss=mk(L_all[tau_idx]),
        var={k: mk(v) for k, v in var.items()},
        es={k: mk(v) for k, v in es.items()},
        scale={k: mk(v) for k, v in sc.items()},
        alphas=tuple(alphas), models=tuple(models), portfolios=portfolios,
    )


def factor_risk_decomposition(df_changes: pd.DataFrame, portfolios: pd.DataFrame, window: int = 504,
                              n_components: int = 3) -> pd.DataFrame:
    """Descompone la varianza diaria de cada cartera (última ventana) en PC1..PCK y residuo.

    Var = d'Sd = sum_k lambda_k E_k^2 + residuo, con E_k = d . v_k la exposición al factor k.
    Devuelve % de varianza por componente y la volatilidad diaria total (EUR).
    """
    data = df_changes.dropna()
    W = data.to_numpy(dtype=float)[-window:]
    _, V = _pca_loadings(W, n_components, None)
    S = (W.T @ W) / len(W)
    D = portfolios[list(data.columns)].to_numpy(dtype=float)
    lam = np.einsum("ik,ij,jk->k", V, S, V)
    E = D @ V
    total = np.einsum("pi,ij,pj->p", D, S, D)
    fac = (E**2) * lam[None, :]
    resid = np.maximum(total - fac.sum(axis=1), 0.0)
    out = pd.DataFrame(100 * np.column_stack([fac, resid]) / np.where(total > 0, total, np.nan)[:, None],
                       index=portfolios.index,
                       columns=[f"PC{k + 1}" for k in range(n_components)] + ["Residuo"])
    out["Vol_diaria_EUR"] = np.sqrt(total)
    return out
