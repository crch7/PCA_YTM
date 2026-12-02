"""Contrastes de calibración de VaR/ES (*backtesting* de modelos de riesgo).

Un VaR al nivel alpha es bueno si (i) las **excepciones** (pérdida > VaR) ocurren con
frecuencia p = 1 - alpha (cobertura incondicional), (ii) no se agrupan en el tiempo
(independencia) y (iii) cuando ocurren, la pérdida media coincide con el ES previsto.

- Kupiec (1995): razón de verosimilitud de cobertura incondicional, chi2(1).
- Christoffersen (1998): independencia (cadena de Markov de primer orden) y cobertura condicional
  (uc + ind), chi2(2).
- Basel (1996): semáforo con 250 días al 99 %: verde 0-4, amarillo 5-9, rojo >=10 excepciones.
- McNeil y Frey (2000): en los días de excepción, la media de (L - ES)/sigma debe ser 0.
- Pérdida cuantílica (*pinball*) como medida comparativa (menor es mejor).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from pca_ytm.risk.var_models import MODEL_LABELS, RiskForecasts

__all__ = [
    "kupiec_pof",
    "christoffersen_independence",
    "basel_traffic_light",
    "mcneil_frey_es_test",
    "pinball_loss",
    "var_backtest_table",
    "rejection_rates",
    "coverage_by_period",
]


def _xlogy(x: float, y: float) -> float:
    return 0.0 if x == 0 else float(x * np.log(y))


def kupiec_pof(hits: np.ndarray, p: float) -> dict[str, float]:
    """Test de cobertura incondicional de Kupiec. hits: 0/1, p = 1 - alpha."""
    hits = np.asarray(hits, dtype=float)
    N, x = len(hits), hits.sum()
    ll0 = _xlogy(N - x, 1 - p) + _xlogy(x, p)
    ph = x / N
    ll1 = _xlogy(N - x, 1 - ph) + _xlogy(x, ph)
    lr = -2.0 * (ll0 - ll1)
    return {"LR_uc": lr, "p_uc": float(stats.chi2.sf(lr, 1)), "N": int(N), "x": int(x), "tasa": ph}


def christoffersen_independence(hits: np.ndarray) -> dict[str, float]:
    """Test de independencia de Christoffersen (matriz de transición 2x2 de las excepciones)."""
    h = np.asarray(hits, dtype=int)
    a, b = h[:-1], h[1:]
    n00 = int(((a == 0) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum()); n11 = int(((a == 1) & (b == 1)).sum())
    n = n00 + n01 + n10 + n11
    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / n if n else 0.0
    ll0 = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    ll1 = (_xlogy(n00, 1 - pi01) + _xlogy(n01, pi01) + _xlogy(n10, 1 - pi11) + _xlogy(n11, pi11))
    lr = max(-2.0 * (ll0 - ll1), 0.0)
    return {"LR_ind": lr, "p_ind": float(stats.chi2.sf(lr, 1)), "n11": n11}


def basel_traffic_light(hits: np.ndarray, window: int = 250) -> dict[str, float]:
    """Proporción de ventanas móviles de 250 días en zona verde/amarilla/roja (solo VaR 99 %)."""
    h = np.asarray(hits, dtype=float)
    if len(h) < window:
        return {"verde": np.nan, "amarilla": np.nan, "roja": np.nan}
    cnt = np.convolve(h, np.ones(window), mode="valid")
    return {"verde": float((cnt <= 4).mean()), "amarilla": float(((cnt >= 5) & (cnt <= 9)).mean()),
            "roja": float((cnt >= 10).mean())}


def mcneil_frey_es_test(loss: np.ndarray, var: np.ndarray, es: np.ndarray, scale: np.ndarray,
                        min_exceptions: int = 8) -> dict[str, float]:
    """H0: el ES no subestima la cola. En excepciones, r = (L - ES)/sigma tiene media 0 (t-test)."""
    m = (loss > var) & (scale > 0)
    n = int(m.sum())
    if n < min_exceptions:
        return {"n_exc": n, "media_exceso": np.nan, "p_ES": np.nan}
    r = (loss[m] - es[m]) / scale[m]
    t = stats.ttest_1samp(r, 0.0, alternative="greater")
    return {"n_exc": n, "media_exceso": float(r.mean()), "p_ES": float(t.pvalue)}


def pinball_loss(loss: np.ndarray, var: np.ndarray, alpha: float) -> float:
    """Pérdida cuantílica media: (L - VaR) (1{L > VaR} - (1 - alpha)) ... en su forma estándar."""
    d = loss - var
    return float(np.mean(np.where(d > 0, alpha * d, (alpha - 1) * d)))


def _oos(index: pd.DatetimeIndex, start: str | None) -> np.ndarray:
    return np.ones(len(index), bool) if start is None else np.asarray(index >= pd.Timestamp(start))


def var_backtest_table(fc: RiskForecasts, oos_start: str | None = None,
                       models: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Tabla (cartera, modelo, alpha) con excepciones y p-valores de los contrastes."""
    models = models or fc.models
    m = _oos(fc.loss.index, oos_start)
    rows = []
    for a in fc.alphas:
        p = 1 - a
        for port in fc.loss.columns:
            L = fc.loss[port].to_numpy()[m]
            for mod in models:
                v = fc.var[(mod, a)][port].to_numpy()[m]
                e = fc.es[(mod, a)][port].to_numpy()[m]
                s = fc.scale[mod][port].to_numpy()[m]
                ok = np.isfinite(v) & np.isfinite(L)
                hits = (L[ok] > v[ok]).astype(int)
                ku = kupiec_pof(hits, p)
                ch = christoffersen_independence(hits)
                lr_cc = ku["LR_uc"] + ch["LR_ind"]
                mf = mcneil_frey_es_test(L[ok], v[ok], e[ok], s[ok])
                rows.append({
                    "cartera": port, "modelo": mod, "alpha": a, "N": ku["N"], "excepciones": ku["x"],
                    "tasa_%": 100 * ku["tasa"], "esperada_%": 100 * p, "p_Kupiec": ku["p_uc"],
                    "p_indep": ch["p_ind"], "p_CC": float(stats.chi2.sf(lr_cc, 2)),
                    "p_ES(McNeil-Frey)": mf["p_ES"], "pinball": pinball_loss(L[ok], v[ok], a),
                    "VaR_medio": float(np.mean(v[ok])),
                })
    return pd.DataFrame(rows).set_index(["alpha", "cartera", "modelo"])


def rejection_rates(table: pd.DataFrame, level: float = 0.05) -> pd.DataFrame:
    """% de carteras donde cada modelo es rechazado (Kupiec, Christoffersen CC) por alpha."""
    t = table.reset_index()
    out = (t.assign(rech_Kupiec=t["p_Kupiec"] < level, rech_CC=t["p_CC"] < level)
             .groupby(["alpha", "modelo"])[["rech_Kupiec", "rech_CC"]].mean() * 100)
    out.columns = ["Rechazo Kupiec (%)", "Rechazo Christoffersen CC (%)"]
    return out


def coverage_by_period(fc: RiskForecasts, periods: dict[str, tuple[str, str]], alpha: float = 0.99,
                       portfolio: str | None = None) -> pd.DataFrame:
    """Tasa de excepciones (%) por modelo en subperiodos (crisis). Esperada: 100 (1 - alpha)."""
    portfolio = portfolio or fc.loss.columns[0]
    L = fc.loss[portfolio]
    rows = {}
    for mod in fc.models:
        hits = (L > fc.var[(mod, alpha)][portfolio])
        rows[MODEL_LABELS.get(mod, mod)] = {
            name: 100 * hits.loc[a:b].mean() for name, (a, b) in periods.items()}
    df = pd.DataFrame(rows).T
    df["Esperada (%)"] = 100 * (1 - alpha)
    return df
