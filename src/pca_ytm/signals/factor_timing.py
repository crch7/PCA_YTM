"""PCA Factor Timing: predicción walk-forward de los factores de la curva.

Idea: en lugar de predecir 11 tipos, se predicen los K factores (nivel,
pendiente, curvatura) y se reconstruye el movimiento esperado de la curva.

Protocolo causal (sin *look-ahead*)
-----------------------------------
En cada fecha de recalibración r (cada refit_every sesiones):

1. PCA (covarianza) sobre las últimas pca_window variaciones diarias (bps):
   media mu y *loadings* V (p x K), con signos y orden alineados con la
   recalibración anterior para que PC1/PC2/PC3 conserven identidad.
2. Los *scores* f_t = (dy_t - mu) V de la ventana de ajuste alimentan el
   modelo (AR(1), VAR(1) con ridge o gradient boosting), que predice
   f_{t+h} con h = 1 + exec_lag (predicción *directa*: sin iterar).
3. Entre r y la siguiente recalibración, modelo, mu y V están
   congelados y se aplican a cada fecha de información t usando solo datos
   hasta t.

exec_lag=1 significa que la señal del cierre t se ejecuta en el cierre
t+1 y gana el movimiento t+1 -> t+2 (ejecución retardada).

Referencias: Diebold y Li (2006) modelan los factores de Nelson-Siegel con
AR(1)/VAR(1); Duffee (2002) muestra que batir al paseo aleatorio en tipos es
difícil; Gu, Kelly y Xiu (2020) y Bianchi, Büchner y Tamoni (2021) para ML.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["FactorTimingForecasts", "walk_forward_factor_forecasts"]

_MAX_LAG = 4  # el modelo "gbm" usa f_t, f_{t-1}, f_{t-2} y la media de 5 días


@dataclass
class FactorTimingForecasts:
    """Resultado de la predicción walk-forward (índice = fecha de información t)."""

    forecasts: pd.DataFrame      # \hat f_{t+h}
    realized: pd.DataFrame       # f_{t+h} observado (proyectado con V y mu vigentes en t)
    sigma: pd.DataFrame          # desviación típica diaria de cada score en la ventana de ajuste
    hist_mean: pd.DataFrame      # media histórica del objetivo en la ventana (benchmark)
    refit_id: pd.Series          # posición (en el índice) de la recalibración vigente en t
    loadings: dict[int, np.ndarray]  # refit_id -> V (p x K)
    tenors: list[str]
    horizon: int
    model: str


# ------------------------------------------------------------------ PCA ---
def _template_signs(V: np.ndarray) -> np.ndarray:
    """Convención de signos: nivel (+), pendiente (+ largo), curvatura (+ vientre)."""
    p = V.shape[0]
    x = np.linspace(-1.0, 1.0, p)
    curv = -(x**2) + np.mean(x**2)
    templates = [np.ones(p), x, curv]
    out = V.copy()
    for k in range(min(V.shape[1], 3)):
        if out[:, k] @ templates[k] < 0:
            out[:, k] *= -1
    return out


def _pca_loadings(window: np.ndarray, K: int, V_prev: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    mu = window.mean(axis=0)
    w, v = np.linalg.eigh(np.cov(window, rowvar=False))
    v = v[:, np.argsort(w)[::-1]]
    cand = v[:, : K + 2]
    if V_prev is None:
        return mu, _template_signs(cand[:, :K])
    V = np.empty((window.shape[1], K))
    free = list(range(cand.shape[1]))
    for k in range(K):  # emparejamiento voraz con la recalibración anterior
        dots = [abs(cand[:, j] @ V_prev[:, k]) for j in free]
        j = free.pop(int(np.argmax(dots)))
        V[:, k] = cand[:, j] * (1.0 if cand[:, j] @ V_prev[:, k] >= 0 else -1.0)
    return mu, V


# -------------------------------------------------------------- modelos ---
def _features(F: np.ndarray, model: str) -> np.ndarray:
    if model in ("ar1", "var1"):
        return F
    # gbm: lags y media corta de los K factores
    n = F.shape[0]
    out = np.full((n, 4 * F.shape[1]), np.nan)
    for t in range(_MAX_LAG, n):
        out[t] = np.concatenate([F[t], F[t - 1], F[t - 2], F[t - 4 : t + 1].mean(axis=0)])
    return out


def _fit_predict(model: str, Xtr: np.ndarray, Ytr: np.ndarray, Xnew: np.ndarray,
                 ridge: float, gbm_params: dict | None) -> np.ndarray:
    ybar = Ytr.mean(axis=0)
    if model == "ar1":
        xbar = Xtr.mean(axis=0)
        var = Xtr.var(axis=0, ddof=1)
        cov = ((Xtr - xbar) * (Ytr - ybar)).sum(axis=0) / (len(Xtr) - 1)
        b = np.where(var > 0, cov / var, 0.0)
        return ybar + (Xnew - xbar) * b
    if model == "var1":
        xbar = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0, ddof=1)
        sd[sd == 0] = 1.0
        Z = (Xtr - xbar) / sd
        B = np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ (Ytr - ybar))
        return ybar + ((Xnew - xbar) / sd) @ B
    if model == "gbm":
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor
        except ImportError as exc:  # pragma: no cover
            raise ImportError("model='gbm' requiere scikit-learn") from exc
        params = dict(max_depth=2, max_iter=80, learning_rate=0.05, min_samples_leaf=50, l2_regularization=1.0, random_state=0)
        params.update(gbm_params or {})
        pred = np.empty((Xnew.shape[0], Ytr.shape[1]))
        for k in range(Ytr.shape[1]):
            pred[:, k] = HistGradientBoostingRegressor(**params).fit(Xtr, Ytr[:, k]).predict(Xnew)
        return pred
    raise ValueError(f"modelo desconocido: {model!r}")


# ------------------------------------------------------- walk-forward -----
def walk_forward_factor_forecasts(
    df_changes: pd.DataFrame,
    model: str = "ar1",
    n_components: int = 3,
    pca_window: int = 504,
    fit_window: int = 504,
    refit_every: int = 21,
    exec_lag: int = 1,
    ridge: float = 10.0,
    gbm_params: dict | None = None,
) -> FactorTimingForecasts:
    """Predicción walk-forward de los scores PC1..PCK (ver docstring del módulo).

    Parameters
    ----------
    df_changes : variaciones diarias en bps (fechas x vencimientos).
    model : "ar1" | "var1" | "gbm".
    exec_lag : retardo de ejecución en sesiones (horizonte de predicción h = 1 + exec_lag).
    ridge : penalización del VAR(1) sobre regresores estandarizados.
    """
    if model not in ("ar1", "var1", "gbm"):
        raise ValueError("model debe ser 'ar1', 'var1' o 'gbm'")
    data = df_changes.dropna()
    X = data.to_numpy(dtype=float)
    idx = data.index
    T, p = X.shape
    K, h = n_components, 1 + exec_lag
    n_hist = fit_window + _MAX_LAG + h + 1
    first_r = max(pca_window, n_hist) - 1
    if T <= first_r + h + 1:
        raise ValueError("Muestra insuficiente para las ventanas elegidas.")

    cols = [f"PC{k + 1}" for k in range(K)]
    fc, rl, sg, hm, rid = [], [], [], [], []
    dates: list[pd.Timestamp] = []
    loadings: dict[int, np.ndarray] = {}
    V_prev = None

    for r in range(first_r, T - h, refit_every):
        mu, V = _pca_loadings(X[r - pca_window + 1 : r + 1], K, V_prev)
        V_prev = V
        loadings[r] = V

        t_end = min(r + refit_every - 1, T - 1 - h)
        s0 = r - n_hist + 1
        F = (X[s0 : t_end + 1] - mu) @ V            # scores hasta t_end (solo pasado de cada t)
        Fin = F[: r - s0 + 1]                       # scores disponibles en r
        N = Fin.shape[0]
        feats = _features(F, model)
        tt = np.arange(max(_MAX_LAG, N - h - fit_window), N - h)
        Xtr, Ytr = feats[tt], Fin[tt + h]
        sigma = Fin[-fit_window:].std(axis=0, ddof=1)

        t_idx = np.arange(r, t_end + 1)
        pred = _fit_predict(model, Xtr, Ytr, feats[t_idx - s0], ridge, gbm_params)
        tgt = (X[t_idx + h] - mu) @ V

        fc.append(pred)
        rl.append(tgt)
        sg.append(np.tile(sigma, (len(t_idx), 1)))
        hm.append(np.tile(Ytr.mean(axis=0), (len(t_idx), 1)))
        rid.extend([r] * len(t_idx))
        dates.extend(idx[t_idx])

    mk = lambda a: pd.DataFrame(np.vstack(a), index=pd.DatetimeIndex(dates), columns=cols)
    return FactorTimingForecasts(
        forecasts=mk(fc), realized=mk(rl), sigma=mk(sg), hist_mean=mk(hm),
        refit_id=pd.Series(rid, index=pd.DatetimeIndex(dates), name="refit_id"),
        loadings=loadings, tenors=list(data.columns), horizon=h, model=model,
    )
