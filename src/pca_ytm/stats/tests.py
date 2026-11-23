"""Contrastes estadísticos para el análisis PCA de la curva de tipos.

Todas las funciones reciben DataFrames con fechas en el índice y vencimientos
en las columnas (``3M`` ... ``30Y``) y devuelven DataFrames o dicts listos para
``display``. Las variaciones deben estar en bps (``compute_yield_changes``).

Referencias metodológicas
-------------------------
- ADF: Dickey y Fuller (1979); Said y Dickey (1984).
- KPSS: Kwiatkowski, Phillips, Schmidt y Shin (1992).
- Jarque-Bera: Jarque y Bera (1987).
- Esfericidad de Bartlett: Bartlett (1950).
- KMO: Kaiser (1974).
- Análisis paralelo: Horn (1965).
- Ljung-Box: Ljung y Box (1978).
- Bootstrap por bloques móviles: Künsch (1989); Politis y Romano (1994).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller, kpss

__all__ = [
    "adf_kpss_table",
    "stationarity_levels_vs_changes",
    "stationarity_by_regime",
    "normality_table",
    "bartlett_sphericity",
    "kmo_measure",
    "sphericity_by_regime",
    "parallel_analysis",
    "ljung_box_squared_scores",
    "block_bootstrap_pca",
]


# --------------------------------------------------------------------------- #
# 1. Estacionariedad
# --------------------------------------------------------------------------- #
def adf_kpss_table(
    df: pd.DataFrame,
    regression: str = "c",
    autolag: str = "AIC",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """ADF (H0: raíz unitaria) y KPSS (H0: estacionariedad) por vencimiento.

    Usar ambos contrastes es deliberado: tienen hipótesis nulas opuestas, así
    que solo cuando coinciden (ADF rechaza y KPSS no rechaza) la conclusión de
    estacionariedad es sólida. Los p-valores de KPSS están truncados a
    [0.01, 0.10] (interpolación de tablas), por lo que se muestran como cota.
    """
    rows = []
    for col in df.columns:
        x = df[col].dropna().to_numpy(dtype=float)
        adf_stat, adf_p, adf_lags, _, _, _ = adfuller(
            x, regression=regression, autolag=autolag,
            result_object=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # aviso por p-valor fuera de tabla
            kpss_stat, kpss_p, _, _ = kpss(x, regression=regression, nlags="auto")
        adf_reject = adf_p < alpha
        kpss_reject = kpss_p < alpha
        if adf_reject and not kpss_reject:
            verdict = "Estacionaria"
        elif not adf_reject and kpss_reject:
            verdict = "Raíz unitaria"
        else:
            verdict = "Contradictorio"
        rows.append(
            {
                "tenor": col,
                "ADF_stat": adf_stat,
                "ADF_p": adf_p,
                "ADF_lags": adf_lags,
                "KPSS_stat": kpss_stat,
                "KPSS_p(cota)": kpss_p,
                "Conclusión": verdict,
            }
        )
    return pd.DataFrame(rows).set_index("tenor")


def stationarity_levels_vs_changes(
    df_levels: pd.DataFrame, df_changes: pd.DataFrame, **kwargs
) -> pd.DataFrame:
    """Tabla ADF/KPSS con niveles y primeras diferencias lado a lado."""
    return pd.concat(
        {
            "Niveles": adf_kpss_table(df_levels, **kwargs),
            "Variaciones diarias": adf_kpss_table(df_changes, **kwargs),
        },
        names=["Serie"],
    )


def stationarity_by_regime(
    regimes_levels: dict[str, pd.DataFrame],
    regimes_changes: dict[str, pd.DataFrame],
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Nº de vencimientos (de p) donde ADF NO rechaza raíz unitaria, por régimen."""
    rows = []
    for label, lev in regimes_levels.items():
        chg = regimes_changes[label]
        p_lev = adf_kpss_table(lev, alpha=alpha)["ADF_p"]
        p_chg = adf_kpss_table(chg, alpha=alpha)["ADF_p"]
        rows.append(
            {
                "Régimen": label,
                "p": lev.shape[1],
                "Niveles: no rechaza H0 (I(1))": int((p_lev >= alpha).sum()),
                "Diferencias: no rechaza H0": int((p_chg >= alpha).sum()),
                "Máx p-valor diferencias": float(p_chg.max()),
            }
        )
    return pd.DataFrame(rows).set_index("Régimen")


def normality_table(df: pd.DataFrame) -> pd.DataFrame:
    """Jarque-Bera, asimetría y curtosis en exceso por vencimiento."""
    rows = []
    for col in df.columns:
        x = df[col].dropna().to_numpy(dtype=float)
        jb, p = stats.jarque_bera(x)
        rows.append(
            {
                "tenor": col,
                "asimetría": stats.skew(x),
                "curtosis_exceso": stats.kurtosis(x),
                "JB": jb,
                "JB_p": p,
            }
        )
    return pd.DataFrame(rows).set_index("tenor")


# --------------------------------------------------------------------------- #
# 2. Idoneidad del PCA: esfericidad de Bartlett y KMO
# --------------------------------------------------------------------------- #
def _corr(df: pd.DataFrame) -> np.ndarray:
    return np.corrcoef(df.dropna().to_numpy(dtype=float), rowvar=False)


def bartlett_sphericity(df: pd.DataFrame) -> dict[str, float]:
    """Test de esfericidad de Bartlett (1950).

    H0: la matriz de correlaciones es la identidad (variables incorrelacionadas,
    PCA inútil). Estadístico:

        chi2 = -(n - 1 - (2p + 5)/6) * ln|R|,   gl = p(p - 1)/2

    El determinante se calcula con ``slogdet`` por estabilidad numérica (con
    correlaciones ~0.99 |R| es minúsculo). Con n grande y colas pesadas el test
    rechaza prácticamente siempre: se interpreta como diagnóstico, no como
    prueba de normalidad multivariante.
    """
    x = df.dropna()
    n, p = x.shape
    R = _corr(x)
    sign, logdet = np.linalg.slogdet(R)
    if sign <= 0:
        raise ValueError("La matriz de correlaciones no es definida positiva.")
    chi2 = -(n - 1 - (2 * p + 5) / 6.0) * logdet
    dof = p * (p - 1) / 2.0
    return {
        "n": n,
        "p": p,
        "log_det_R": float(logdet),
        "chi2": float(chi2),
        "gl": float(dof),
        "p_valor": float(stats.chi2.sf(chi2, dof)),
        "corr_media_abs": float(np.abs(R[np.triu_indices(p, 1)]).mean()),
    }


def kmo_measure(df: pd.DataFrame) -> tuple[float, pd.Series]:
    """Medida Kaiser-Meyer-Olkin (Kaiser, 1974): global y por variable.

    Compara correlaciones simples con correlaciones parciales (anti-imagen).
    Si las parciales son pequeñas frente a las simples, hay factores comunes
    y el PCA es adecuado. Regla orientativa: >0.9 excelente, 0.8-0.9 muy
    bueno, 0.7-0.8 aceptable, <0.5 inadecuado.
    """
    x = df.dropna()
    R = _corr(x)
    inv = np.linalg.pinv(R)
    d = np.sqrt(np.diag(inv))
    partial = -inv / np.outer(d, d)
    np.fill_diagonal(R, 0.0)
    np.fill_diagonal(partial, 0.0)
    r2, p2 = R**2, partial**2
    kmo_i = r2.sum(axis=0) / (r2.sum(axis=0) + p2.sum(axis=0))
    kmo_all = r2.sum() / (r2.sum() + p2.sum())
    return float(kmo_all), pd.Series(kmo_i, index=x.columns, name="KMO")


def sphericity_by_regime(regimes_changes: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Bartlett + KMO global para cada régimen/muestra."""
    rows = []
    for label, df in regimes_changes.items():
        b = bartlett_sphericity(df)
        k, _ = kmo_measure(df)
        rows.append({"Régimen": label, **b, "KMO": k})
    return pd.DataFrame(rows).set_index("Régimen")


# --------------------------------------------------------------------------- #
# 3. Número de componentes: análisis paralelo de Horn
# --------------------------------------------------------------------------- #
def parallel_analysis(
    df: pd.DataFrame,
    n_iter: int = 500,
    quantile: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    """Análisis paralelo de Horn (1965) con permutaciones por columna.

    Se permuta cada columna de forma independiente (rompe la dependencia
    cruzada, conserva las distribuciones marginales y sus colas pesadas) y se
    obtiene la distribución nula de autovalores de la matriz de correlaciones.
    Se retiene el componente k si su autovalor observado supera el percentil
    ``quantile`` del nulo. Se incluye también el criterio de Kaiser (lambda>1).
    """
    x = df.dropna().to_numpy(dtype=float)
    n, p = x.shape
    rng = np.random.default_rng(seed)
    obs = np.sort(np.linalg.eigvalsh(np.corrcoef(x, rowvar=False)))[::-1]
    null = np.empty((n_iter, p))
    for b in range(n_iter):
        xp = np.column_stack([rng.permutation(x[:, j]) for j in range(p)])
        null[b] = np.sort(np.linalg.eigvalsh(np.corrcoef(xp, rowvar=False)))[::-1]
    thr = np.quantile(null, quantile, axis=0)
    out = pd.DataFrame(
        {
            "autovalor_obs": obs,
            f"umbral_P{int(quantile * 100)}": thr,
            "retiene_Horn": obs > thr,
            "retiene_Kaiser": obs > 1.0,
        },
        index=[f"PC{k}" for k in range(1, p + 1)],
    )
    return out


# --------------------------------------------------------------------------- #
# 4. Heterocedasticidad de los factores: Ljung-Box sobre scores^2
# --------------------------------------------------------------------------- #
def ljung_box_squared_scores(
    scores: pd.DataFrame, lags: tuple[int, ...] = (10, 20)
) -> pd.DataFrame:
    """Ljung-Box (1978) sobre scores al cuadrado (efectos ARCH / clustering).

    H0: sin autocorrelación en f_t^2. Rechazar indica volatilidad agrupada:
    los autovalores no son constantes y la covarianza muestral promedia
    regímenes distintos (motiva la comparación por periodos y el rolling PCA).
    """
    rows = []
    for col in scores.columns:
        lb = acorr_ljungbox(scores[col].dropna() ** 2, lags=list(lags))
        for lag in lags:
            rows.append(
                {
                    "factor": col,
                    "lag": lag,
                    "LB_stat": float(lb.loc[lag, "lb_stat"]),
                    "LB_p": float(lb.loc[lag, "lb_pvalue"]),
                }
            )
    return pd.DataFrame(rows).set_index(["factor", "lag"])


# --------------------------------------------------------------------------- #
# 5. Incertidumbre muestral de la solución PCA: bootstrap por bloques
# --------------------------------------------------------------------------- #
def _eig_cov(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w, v = np.linalg.eigh(np.cov(x, rowvar=False))
    order = np.argsort(w)[::-1]
    return w[order], v[:, order]


def block_bootstrap_pca(
    df: pd.DataFrame,
    n_components: int = 3,
    n_boot: int = 500,
    block_size: int = 20,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Intervalos bootstrap (bloques móviles) de EVR y loadings del PCA (cov).

    Los bloques preservan la dependencia en volatilidad de las variaciones
    diarias (Künsch, 1989), que un bootstrap iid ignoraría. Los autovectores
    remuestreados se alinean en signo con la estimación puntual (el signo
    absoluto es arbitrario; aplicar luego la convención del notebook).

    Devuelve
    --------
    evr_ci : DataFrame (PCk x [estimación, lo, hi]) en proporción de varianza.
    load_ci : DataFrame (tenor x MultiIndex[PCk, estadístico]) con estimación,
        lo y hi de cada loading.
    """
    x = df.dropna().to_numpy(dtype=float)
    n, p = x.shape
    w0, v0 = _eig_cov(x)
    n_blocks = int(np.ceil(n / block_size))
    max_start = n - block_size
    rng = np.random.default_rng(seed)

    evr = np.empty((n_boot, n_components))
    load = np.empty((n_boot, p, n_components))
    for b in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]
        w, v = _eig_cov(x[idx])
        evr[b] = w[:n_components] / w.sum()
        for k in range(n_components):
            sgn = np.sign(v[:, k] @ v0[:, k]) or 1.0
            load[b, :, k] = sgn * v[:, k]

    lo, hi = alpha / 2, 1 - alpha / 2
    pcs = [f"PC{k + 1}" for k in range(n_components)]
    evr_ci = pd.DataFrame(
        {
            "estimación": w0[:n_components] / w0.sum(),
            "lo": np.quantile(evr, lo, axis=0),
            "hi": np.quantile(evr, hi, axis=0),
        },
        index=pcs,
    )
    cols = {}
    for k, pc in enumerate(pcs):
        cols[(pc, "estimación")] = v0[:, k]
        cols[(pc, "lo")] = np.quantile(load[:, :, k], lo, axis=0)
        cols[(pc, "hi")] = np.quantile(load[:, :, k], hi, axis=0)
    load_ci = pd.DataFrame(cols, index=df.columns)
    load_ci.columns = pd.MultiIndex.from_tuples(load_ci.columns)
    return evr_ci, load_ci
