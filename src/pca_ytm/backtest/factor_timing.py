"""Evaluación y backtest de la estrategia PCA Factor Timing.

Dos preguntas separadas (como pide el enunciado de la estrategia):

1. **¿Predice el modelo?**  forecast_accuracy_table: R² fuera de muestra
   frente a la media histórica (Campbell y Thompson, 2008), correlación
   (IC), tasa de acierto de signo con test binomial y test de Clark y West
   (2007) para modelos anidados.
2. **¿Gana dinero?**  run_factor_timing_backtest: convierte la predicción en
   un perfil de DV01 y calcula P&L neto de costes.

Construcción de la posición
---------------------------
Los *loadings* son ortonormales, así que un perfil de DV01 proporcional a
v_k solo está expuesto al factor k: para d = -sum_k q_k v_k el P&L
-d·dy = sum_k q_k f_k (exposición pura al score f_k). q_k > 0 es una
apuesta a que el factor sube (tipos al alza en la forma de PC_k):

- PC1 (nivel):    q>0 => DV01 negativo en toda la curva (corto duración).
- PC2 (pendiente): q>0 => corto el tramo corto, largo el tramo largo en DV01
  (aplanador/empinador según signo, neutral en DV01 total por construcción
  aproximada de ortogonalidad con PC1).
- PC3 (curvatura): q>0 => butterfly neutral a nivel y pendiente.

P&L (EUR) = -sum_i DV01_i · dy_i(bps);  coste = half_spread(bps) · sum|ΔDV01|.
No se modelan carry, roll-down ni repo (ver README de la estrategia).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from pca_ytm.signals.factor_timing import FactorTimingForecasts

__all__ = [
    "forecast_accuracy_table",
    "build_factor_signals",
    "FactorTimingBacktest",
    "run_factor_timing_backtest",
    "performance_summary",
    "cost_sensitivity",
    "permutation_sharpe_pvalue",
]


# ------------------------------------------------------------ predicción ---
def _oos_mask(index: pd.DatetimeIndex, oos_start: str | None) -> np.ndarray:
    return np.ones(len(index), bool) if oos_start is None else (index >= pd.Timestamp(oos_start))


def forecast_accuracy_table(res: FactorTimingForecasts, oos_start: str | None = "2010-01-01") -> pd.DataFrame:
    """Capacidad predictiva por factor (periodo fuera de muestra oos_start→fin)."""
    m = _oos_mask(res.forecasts.index, oos_start)
    rows = []
    for pc in res.forecasts.columns:
        y = res.realized[pc].to_numpy()[m]
        f = res.forecasts[pc].to_numpy()[m]
        b = res.hist_mean[pc].to_numpy()[m]
        sse_model, sse_bench = np.sum((y - f) ** 2), np.sum((y - b) ** 2)
        r2 = 1.0 - sse_model / sse_bench
        ic = np.corrcoef(f, y)[0, 1]
        nz = (f != 0) & (y != 0)
        hits = int((np.sign(f[nz]) == np.sign(y[nz])).sum())
        n = int(nz.sum())
        p_hit = stats.binomtest(hits, n, 0.5, alternative="greater").pvalue
        # Clark-West: adj_t = (y-b)^2 - [(y-f)^2 - (b-f)^2]; H1: el modelo mejora al benchmark
        adj = (y - b) ** 2 - ((y - f) ** 2 - (b - f) ** 2)
        ols = sm.OLS(adj, np.ones_like(adj)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        p_cw = stats.norm.sf(ols.tvalues[0])
        rows.append({"factor": pc, "n_obs": len(y), "R2_OOS": r2, "IC": ic,
                     "hit_rate": hits / n, "p_hit(binom)": p_hit, "CW_t": ols.tvalues[0], "p_CW": p_cw})
    return pd.DataFrame(rows).set_index("factor")


# --------------------------------------------------------------- señales ---
def build_factor_signals(
    res: FactorTimingForecasts,
    factors: tuple[int, ...] = (0, 1, 2),
    mode: str = "sign",
    deadband_z: float = 0.0,
    full_size_z: float = 0.25,
    ema_halflife: float | None = None,
) -> pd.DataFrame:
    """Exposición deseada q a cada factor (en unidades de DV01 por bp de score).

    mode='sign': q = sign(f_hat)/sigma si |f_hat|/sigma > deadband_z.
    mode='prop': q = clip(f_hat/(full_size_z·sigma), -1, 1)/sigma.
    Dividir por sigma da a cada factor el mismo riesgo diario ex-ante.
    ema_halflife suaviza q (causal) para reducir rotación.
    """
    z = res.forecasts / res.sigma
    if mode == "sign":
        s = np.sign(z).where(z.abs() > deadband_z, 0.0)
    elif mode == "prop":
        s = (z / full_size_z).clip(-1, 1)
        s = s.where(z.abs() > deadband_z, 0.0)
    else:
        raise ValueError("mode debe ser 'sign' o 'prop'")
    q = s / res.sigma
    keep = [res.forecasts.columns[k] for k in factors]
    q = q[keep].reindex(columns=res.forecasts.columns, fill_value=0.0).fillna(0.0)
    q.loc[:, [c for c in q.columns if c not in keep]] = 0.0
    if ema_halflife:
        q = q.ewm(halflife=ema_halflife, adjust=False).mean()
    return q


# -------------------------------------------------------------- backtest ---
@dataclass
class FactorTimingBacktest:
    daily: pd.DataFrame        # índice = fecha de tenencia; gross, cost, net (EUR), equity, scale
    dv01: pd.DataFrame         # perfil de DV01 (EUR/bp) mantenido cada día
    q: pd.DataFrame            # exposición a factores (antes del escalado de riesgo)
    d_dy: pd.DataFrame         # dy (bps) realizado cada día de tenencia
    initial_capital: float
    half_spread_bps: float


def run_factor_timing_backtest(
    res: FactorTimingForecasts,
    df_changes: pd.DataFrame,
    q: pd.DataFrame,
    initial_capital: float = 1_000_000.0,
    target_annual_vol: float = 0.05,
    half_spread_bps: float = 0.15,
    vol_lambda: float = 0.97,
    min_vol_obs: int = 60,
    max_scale: float | None = None,
) -> FactorTimingBacktest:
    """P&L diario en EUR con escalado de riesgo causal y costes por DV01 negociado.

    La señal de la fecha t se mantiene el día t + h (h = 1 + exec_lag) y
    gana dy_{t+h}. El escalado usa la volatilidad EWMA del P&L sin escalar
    hasta el día anterior (nunca información futura).
    """
    h = res.horizon
    dy = df_changes[res.tenors].dropna()
    pos_idx = {d: i for i, d in enumerate(dy.index)}
    rows = np.array([pos_idx[d] for d in res.forecasts.index])
    hold_rows = rows + h
    valid = hold_rows < len(dy)
    rows, hold_rows = rows[valid], hold_rows[valid]
    dates_info = res.forecasts.index[valid]

    # d0_t = -V_{r(t)} q_t   (DV01 por unidad, antes de escalar)
    K = q.shape[1]
    d0 = np.empty((len(dates_info), len(res.tenors)))
    rid = res.refit_id.to_numpy()[valid]
    qv = q.to_numpy()[valid]
    for r in np.unique(rid):
        m = rid == r
        d0[m] = -(qv[m] @ res.loadings[int(r)].T)

    hold_dates = dy.index[hold_rows]
    dY = dy.to_numpy()[hold_rows]
    D0 = pd.DataFrame(d0, index=hold_dates, columns=res.tenors)
    dY_df = pd.DataFrame(dY, index=hold_dates, columns=res.tenors)
    pnl0 = pd.Series(-(d0 * dY).sum(axis=1), index=hold_dates)

    # escalado causal: sigma_{t-1} del P&L sin escalar (EWMA, mínimo min_vol_obs)
    var = (pnl0**2).ewm(alpha=1 - vol_lambda, adjust=False, min_periods=min_vol_obs).mean()
    sigma_prev = np.sqrt(var.shift(1))
    target_daily = target_annual_vol * initial_capital / np.sqrt(252.0)
    scale = (target_daily / sigma_prev).replace([np.inf, -np.inf], np.nan)
    if max_scale is not None:
        scale = scale.clip(upper=max_scale)
    scale = scale.fillna(0.0)

    D = D0.mul(scale, axis=0)
    gross = -(D * dY_df).sum(axis=1)
    turnover = D.diff().abs().sum(axis=1)
    turnover.iloc[0] = D.iloc[0].abs().sum()
    cost = half_spread_bps * turnover
    net = gross - cost
    daily = pd.DataFrame({"gross": gross, "cost": cost, "net": net, "turnover": turnover,
                          "scale": scale, "equity": initial_capital + net.cumsum()})
    return FactorTimingBacktest(daily=daily, dv01=D, q=q.loc[dates_info], d_dy=dY_df,
                                initial_capital=initial_capital, half_spread_bps=half_spread_bps)


# ---------------------------------------------------------------- métricas ---
def performance_summary(bt: FactorTimingBacktest, oos_start: str | None = "2010-01-01") -> pd.Series:
    d = bt.daily
    d = d[_oos_mask(d.index, oos_start)]
    active = d["scale"] > 0
    d = d[active]
    ret = d["net"] / bt.initial_capital
    eq = bt.initial_capital + d["net"].cumsum()
    dd = (eq / eq.cummax() - 1.0).min()
    ann = 252.0
    sharpe = np.sqrt(ann) * ret.mean() / ret.std(ddof=1) if ret.std(ddof=1) > 0 else np.nan
    sharpe_g = np.sqrt(ann) * (d["gross"] / bt.initial_capital).mean() / (d["gross"] / bt.initial_capital).std(ddof=1)
    gross_t, cost_t = d["gross"].sum(), d["cost"].sum()
    be = gross_t / d["turnover"].sum() if d["turnover"].sum() > 0 else np.nan
    return pd.Series({
        "Días_activos": int(len(d)),
        "Net_PnL_EUR": d["net"].sum(), "Gross_PnL_EUR": gross_t, "Costes_EUR": cost_t,
        "Rent_anual_%": 100 * ret.mean() * ann, "Vol_anual_%": 100 * ret.std(ddof=1) * np.sqrt(ann),
        "Sharpe_neto": sharpe, "Sharpe_bruto": sharpe_g, "MaxDD_%": 100 * dd,
        "Hit_diario_%": 100 * (d["net"] > 0).mean(),
        "Rotación_DV01_EUR/bp": d["turnover"].sum(), "Breakeven_c*_bps": be,
    })


def cost_sensitivity(bt: FactorTimingBacktest, grid_bps=(0.0, 0.1, 0.15, 0.25, 0.5, 1.0),
                     oos_start: str | None = "2010-01-01") -> pd.DataFrame:
    """Sharpe y P&L neto para distintos half-spreads (el coste es lineal en la rotación)."""
    d = bt.daily[_oos_mask(bt.daily.index, oos_start)]
    d = d[d["scale"] > 0]
    out = []
    for c in grid_bps:
        net = d["gross"] - c * d["turnover"]
        r = net / bt.initial_capital
        out.append({"half_spread_bps": c, "Net_PnL_EUR": net.sum(),
                    "Sharpe_neto": np.sqrt(252) * r.mean() / r.std(ddof=1)})
    return pd.DataFrame(out).set_index("half_spread_bps")


def permutation_sharpe_pvalue(bt: FactorTimingBacktest, n_perm: int = 1000, min_shift: int = 60,
                              oos_start: str | None = "2010-01-01", seed: int = 0) -> dict[str, float]:
    """Test de permutación (desplazamientos circulares) del Sharpe bruto.

    Se desplaza el perfil de DV01 respecto a los movimientos de la curva: conserva
    la estructura temporal de la posición y rompe su relación con el futuro.
    H0: la señal no tiene contenido predictivo. p = P(Sharpe_perm >= Sharpe_obs).
    """
    m = _oos_mask(bt.dv01.index, oos_start) & (bt.daily["scale"].to_numpy() > 0)
    D, Y = bt.dv01.to_numpy()[m], bt.d_dy.to_numpy()[m]
    n = len(D)
    sharpe = lambda pnl: pnl.mean() / pnl.std(ddof=1) if pnl.std(ddof=1) > 0 else 0.0
    obs = sharpe(-(D * Y).sum(axis=1))
    rng = np.random.default_rng(seed)
    perm = np.array([sharpe(-(np.roll(D, int(s), axis=0) * Y).sum(axis=1))
                     for s in rng.integers(min_shift, n - min_shift, n_perm)])
    return {"Sharpe_bruto_diario": obs, "Sharpe_anual": obs * np.sqrt(252),
            "p_valor": (1 + int((perm >= obs).sum())) / (1 + n_perm)}
