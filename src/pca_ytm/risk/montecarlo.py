"""Monte Carlo para evaluar los propios contrastes de VaR.

Pregunta que responde: con N días de evaluación, ¿qué tan fácil es detectar que un VaR 99 %
supera la tasa nominal? Se simulan secuencias de excepciones (Bernoulli, o cadena de Markov si hay
agrupamiento) y se aplican los mismos contrastes de var_backtest.
No simula la curva ni el VaR: para carteras lineales eso no añadiría información (ver notebook).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["kupiec_power", "independence_power", "sample_size_for_power"]


def _xlogy(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.where(x == 0, 0.0, x * np.log(np.where(y > 0, y, 1.0)))


def kupiec_power(n_obs: int, p_nominal: float, true_rates, n_sim: int = 5000, level: float = 0.05,
                 seed: int = 0) -> pd.DataFrame:
    """% de simulaciones en que Kupiec rechaza H0: tasa = p_nominal cuando la tasa real es true_rates.

    Para true_rates = p_nominal es el tamaño del contraste (debería ser ≈ level).
    """
    rng = np.random.default_rng(seed)
    crit = stats.chi2.ppf(1 - level, 1)
    rows = {}
    for q in np.atleast_1d(true_rates):
        x = rng.binomial(n_obs, q, size=n_sim).astype(float)
        ph = x / n_obs
        lr = -2.0 * ((_xlogy(n_obs - x, 1 - p_nominal) + _xlogy(x, p_nominal))
                     - (_xlogy(n_obs - x, 1 - ph) + _xlogy(x, ph)))
        rows[float(q)] = float(np.mean(lr > crit) * 100)
    return pd.Series(rows, name=f"Rechazo Kupiec (%), N={n_obs}").rename_axis("tasa real de excepciones")


def _markov_hits(n_obs: int, p: float, pi11: float, n_sim: int, rng) -> np.ndarray:
    """Secuencias de excepciones con tasa marginal p y P(exc. hoy | exc. ayer) = pi11."""
    pi01 = p * (1 - pi11) / (1 - p)               # mantiene la tasa estacionaria p
    u = rng.random((n_sim, n_obs))
    h = np.zeros((n_sim, n_obs), dtype=np.int8)
    h[:, 0] = u[:, 0] < p
    for t in range(1, n_obs):
        thr = np.where(h[:, t - 1] == 1, pi11, pi01)
        h[:, t] = u[:, t] < thr
    return h


def independence_power(n_obs: int, p: float, pi11_grid, n_sim: int = 2000, level: float = 0.05,
                       seed: int = 0) -> pd.Series:
    """% de rechazos del test de independencia de Christoffersen cuando las excepciones se agrupan.

    pi11 = p es independencia (tamaño); pi11 = 0.1 significa que, tras una excepción, la
    probabilidad de otra al día siguiente es 10 % en lugar de p.
    """
    rng = np.random.default_rng(seed)
    crit = stats.chi2.ppf(1 - level, 1)
    out = {}
    for pi11 in np.atleast_1d(pi11_grid):
        h = _markov_hits(n_obs, p, float(pi11), n_sim, rng)
        a, b = h[:, :-1], h[:, 1:]
        n00 = ((a == 0) & (b == 0)).sum(1).astype(float); n01 = ((a == 0) & (b == 1)).sum(1).astype(float)
        n10 = ((a == 1) & (b == 0)).sum(1).astype(float); n11 = ((a == 1) & (b == 1)).sum(1).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            pi01 = np.where(n00 + n01 > 0, n01 / (n00 + n01), 0.0)
            p11 = np.where(n10 + n11 > 0, n11 / (n10 + n11), 0.0)
            pi = (n01 + n11) / (n00 + n01 + n10 + n11)
        ll0 = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
        ll1 = _xlogy(n00, 1 - pi01) + _xlogy(n01, pi01) + _xlogy(n10, 1 - p11) + _xlogy(n11, p11)
        lr = np.maximum(-2.0 * (ll0 - ll1), 0.0)
        out[float(pi11)] = float(np.mean(lr > crit) * 100)
    return pd.Series(out, name=f"Rechazo independencia (%), N={n_obs}").rename_axis("P(exc. hoy | exc. ayer)")


def sample_size_for_power(p_nominal: float, true_rate: float, power: float = 0.8,
                          grid=(250, 500, 1000, 2000, 5000, 10000, 20000), n_sim: int = 3000,
                          seed: int = 0) -> pd.Series:
    """Potencia de Kupiec para detectar true_rate en función de N (qué muestra hace falta)."""
    res = {int(n): float(kupiec_power(int(n), p_nominal, [true_rate], n_sim, seed=seed).iloc[0]) for n in grid}
    return pd.Series(res, name=f"Potencia Kupiec (%) para {true_rate:.2%} vs {p_nominal:.2%}").rename_axis("N días")
