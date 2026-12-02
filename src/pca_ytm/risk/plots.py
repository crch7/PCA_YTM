"""Gráficos explicativos para la sección de riesgo (VaR/ES, cobertura, estrés, risk targeting).

Convenciones: una entidad = un color en todos los gráficos; gris para lo que no es el foco;
azul/rojo para ganancia/pérdida; mallas suaves y etiquetas directas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch

from pca_ytm.risk.pca_utils import pca_loadings
from pca_ytm.risk.var_models import MODELS, MODEL_LABELS

# ------------------------------------------------------------------ estilo ---
BLUE, ORANGE, AQUA, RED, GREEN, VIOLET, GREY, DGREY = (
    "#257de0", "#f47230", "#00b894", "#ec4647", "#008a17", "#6a4ce2", "#b5b5b5", "#6b6b6b")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

PC_COLORS = {"PC1": BLUE, "PC2": ORANGE, "PC3": AQUA, "Residuo": GREY}
# modelos protagonistas; el resto va en gris
MODEL_COLORS = {"pca3_ewma": ORANGE, "pca3_ewma_idio": BLUE, "pca3_ewma_fhs": GREEN}
HEDGE_COLORS = {"none": GREY, "dv01": DGREY, "pca1": "#999999", "pca2": VIOLET, "pca3": RED,
                "pca3r": BLUE, "pca3w": AQUA, "minvar": GREEN}


def _style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(INK)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6)
        ax.set_axisbelow(True)


def _title(ax, text, sub=None):
    ax.set_title(text, loc="left", fontsize=10, fontweight="bold", color=INK, pad=17 if sub else 6)
    if sub:
        ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=7.5, color=MUTED, va="bottom")


def _plain(ax, axis="y"):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    f = FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}")
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(LogLocator(base=10, numticks=12))
    a.set_major_formatter(f)
    a.set_minor_formatter(NullFormatter())


HEDGE_SHORT = {"none": "Sin cobertura", "dv01": "DV01", "pca1": "PCA-1", "pca2": "PCA-2", "pca3": "PCA-3 exacta",
               "pca3r": "PCA-3 reg. (3 inst.)", "pca3w": "PCA-3 reg. (4 inst.)", "minvar": "Mín. varianza",
               "minvarw": "Mín. var. (4 inst.)"}


def _mcolor(m):
    return MODEL_COLORS.get(m, GREY)


def _short(port: str) -> str:
    return port.split(" (")[0]


# ------------------------------------------------------- 1. factores y carteras ---
def plot_factor_exposures(df_changes: pd.DataFrame, portfolios: pd.DataFrame, window: int = 504):
    """Loadings de PC1-PC3 y perfil de DV01 de cada cartera con su exposición E_k a cada factor."""
    data = df_changes.dropna()
    tenors = list(data.columns)
    W = data.to_numpy(dtype=float)[-window:]
    _, V = pca_loadings(W, 3, None)
    n = len(portfolios)
    fig = plt.figure(figsize=(12.5, 6.4))
    gs = fig.add_gridspec(2, n, height_ratios=[1.15, 1], hspace=0.55, wspace=0.3)
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(len(tenors))
    for k, c in zip(range(3), (BLUE, ORANGE, AQUA)):
        ax.plot(x, V[:, k], color=c, lw=2, marker="o", ms=4)
        ax.text(x[-1] + 0.15, V[-1, k], f"PC{k + 1}", color=c, fontsize=9, va="center", fontweight="bold")
    ax.axhline(0, color="#999", lw=0.6)
    ax.set_xticks(x, tenors)
    ax.set_xlim(-0.3, len(tenors) - 0.3 + 0.6)
    ax.set_ylabel("loading")
    _style(ax)
    _title(ax, "Qué mide cada factor: nivel (PC1), pendiente (PC2) y curvatura (PC3)",
           f"Loadings de la última ventana de {window} sesiones")
    for i, (name, row) in enumerate(portfolios.iterrows()):
        a = fig.add_subplot(gs[1, i])
        vals = row.reindex(tenors).to_numpy(dtype=float) / 1e3
        a.bar(x, vals, color=[BLUE if v >= 0 else RED for v in vals], width=0.7)
        a.axhline(0, color="#999", lw=0.6)
        a.set_xticks(x, tenors, rotation=90, fontsize=7)
        E = row.reindex(tenors).to_numpy(dtype=float) @ V / 1e3
        a.set_title(_short(name), fontsize=8.5, loc="left", color=INK, fontweight="bold")
        a.set_xlabel("E = " + " · ".join(f"{e:+.1f}" for e in E), fontsize=7.5, labelpad=3)
        if i == 0:
            a.set_ylabel("DV01 (miles EUR/bp)")
        _style(a)
    fig.suptitle("Las carteras de prueba y su exposición a los factores (E = PC1 · PC2 · PC3, miles EUR por σ-bp)",
                 x=0.01, ha="left", fontsize=9, color=MUTED, y=0.02)
    return fig


def plot_risk_decomposition(decomp: pd.DataFrame, title="De dónde viene el riesgo de cada cartera",
                            subtitle="% de la varianza diaria en la última ventana de 504 sesiones"):
    """Barras horizontales apiladas: % de varianza en PC1, PC2, PC3 y residuo."""
    d = decomp[["PC1", "PC2", "PC3", "Residuo"]].fillna(0)[::-1]
    fig, ax = plt.subplots(figsize=(10.5, 0.75 * len(d) + 1.6))
    left = np.zeros(len(d))
    for c in d.columns:
        ax.barh(range(len(d)), d[c], left=left, color=PC_COLORS[c], height=0.62, edgecolor="white", lw=1.5, label=c)
        for i, (v, l) in enumerate(zip(d[c], left)):
            if v >= 6:
                ax.text(l + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
        left += d[c].to_numpy()
    ax.set_yticks(range(len(d)), [_short(i) if len(i) < 38 else _short(i)[:38] for i in d.index], fontsize=8.5)
    for i, vol in enumerate(decomp["Vol_diaria_EUR"][::-1]):
        ax.text(101, i, f"σ = {vol:,.0f} €", va="center", fontsize=7.5, color=MUTED)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% de la varianza")
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    _style(ax, grid=None)
    _title(ax, title, subtitle)
    fig.tight_layout()
    return fig


# --------------------------------------------------------- 2. calibración VaR ---
def plot_exception_rates(table: pd.DataFrame, alpha: float = 0.99, clip: float = 10.0):
    """Tasa de excepciones por modelo y cartera frente a la esperada; ok = Kupiec no rechaza al 5 %."""
    ports = list(dict.fromkeys(table.index.get_level_values("cartera")))
    t = table.sort_index().xs(alpha, level="alpha")
    fig, axes = plt.subplots(1, len(ports), figsize=(3.9 * len(ports), 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    order = list(MODELS)[::-1]
    for ax, port in zip(axes, ports):
        sub = t.xs(port, level="cartera").reindex(order)
        for i, (m, r) in enumerate(sub.iterrows()):
            v = r["tasa_%"]
            ax.barh(i, min(v, clip), color=_mcolor(m), height=0.62)
            ok = r["p_Kupiec"] >= 0.05
            lab = f"{v:.2f}%  " + ("ok" if ok else "rechazo")
            ax.text(min(v, clip) + 0.15, i, lab + (" >" if v > clip else ""), va="center", fontsize=7.5,
                    color=GREEN if ok else RED)
        ax.axvline(100 * (1 - alpha), color=INK, lw=1, ls="--")
        ax.set_xlim(0, clip * 1.35)
        ax.set_title(_short(port), fontsize=9, loc="left", fontweight="bold", color=INK)
        ax.set_xlabel("% de días con excepción")
        _style(ax, grid="x")
    axes[0].set_yticks(range(len(order)), [MODEL_LABELS[m] for m in order], fontsize=8)
    fig.suptitle(f"Tasa de excepciones del VaR {int(alpha * 100)} % (línea = {100 * (1 - alpha):.0f} % esperado; "
                 f"ok = Kupiec no rechaza; las barras se cortan en {clip:.0f} %)", x=0.01, ha="left", fontsize=9.5,
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


def plot_exceptions_timeline(fc, portfolio: str, alpha: float = 0.99,
                             models=("pca3_ewma", "pca3_ewma_idio", "pca3_ewma_fhs")):
    """Pérdida diaria y VaR previsto; los puntos son excepciones. Un panel por modelo."""
    L = fc.loss[portfolio] / 1e3
    fig, axes = plt.subplots(len(models), 1, figsize=(12.5, 2.6 * len(models)), sharex=True, sharey=True)
    for ax, m in zip(np.atleast_1d(axes), models):
        v = fc.var[(m, alpha)][portfolio] / 1e3
        hit = L > v
        ax.plot(L.index, L, color=GREY, lw=0.4)
        ax.plot(v.index, v, color=_mcolor(m), lw=1.2)
        ax.scatter(L.index[hit], L[hit], s=9, color=RED, zorder=3)
        ax.set_ylabel("miles EUR")
        _style(ax)
        _title(ax, f"{MODEL_LABELS[m]}: {int(hit.sum())} excepciones ({100 * hit.mean():.2f} %; esperado "
                   f"{100 * (1 - alpha):.0f} %)")
    fig.suptitle(f"{_short(portfolio)} — pérdida diaria (gris), VaR {int(alpha * 100)} % (línea) y excepciones (rojo)",
                 x=0.01, ha="left", fontsize=10, color=MUTED, y=1.0)
    fig.tight_layout()
    return fig


def plot_basel_zones(fc, portfolio: str, models=("duration", "cov_sample", "pca3_ewma", "pca3_ewma_idio",
                                                 "pca3_ewma_fhs"), alpha: float = 0.99, window: int = 250):
    """Excepciones en ventanas móviles de 250 días sobre las zonas verde/amarilla/roja de Basilea."""
    fig, ax = plt.subplots(figsize=(12.5, 4.2))
    idx = fc.loss.index[window - 1:]
    cap, off = 40, []
    for m in models:
        hits = (fc.loss[portfolio] > fc.var[(m, alpha)][portfolio]).to_numpy(dtype=float)
        cnt = np.convolve(hits, np.ones(window), mode="valid")
        if cnt.mean() > cap:
            off.append(f"{MODEL_LABELS[m]} (≈{cnt.mean():.0f})")
            continue
        ax.plot(idx, cnt, color=_mcolor(m), lw=1.6 if m in MODEL_COLORS else 0.9, alpha=1 if m in MODEL_COLORS else 0.8,
                label=MODEL_LABELS[m])
    top = cap
    ax.axhspan(0, 4.5, color=GREEN, alpha=0.08, lw=0)
    ax.axhspan(4.5, 9.5, color="#f2a600", alpha=0.14, lw=0)
    ax.axhspan(9.5, top, color=RED, alpha=0.10, lw=0)
    for y, t in ((2, "verde"), (7, "amarilla"), (11.5, "roja")):
        ax.text(idx[0], y, t, fontsize=8, color=MUTED, va="center")
    ax.set_ylim(0, top)
    if off:
        ax.text(0.99, 0.97, "Fuera de escala: " + "; ".join(off), transform=ax.transAxes, ha="right", va="top",
                fontsize=7.5, color=MUTED)
    ax.set_ylabel("excepciones en 250 días")
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.1))
    _style(ax)
    _title(ax, f"Semáforo de Basilea — {_short(portfolio)}",
           f"Excepciones del VaR {int(alpha * 100)} % en ventanas móviles de {window} días")
    fig.tight_layout()
    return fig


def plot_rejection_rates(rejection: pd.DataFrame):
    """% de las carteras aleatorias en que cada modelo es rechazado (Kupiec y Christoffersen CC)."""
    alphas = sorted(rejection.index.get_level_values("alpha"), reverse=True)
    alphas = list(dict.fromkeys(alphas))
    fig, axes = plt.subplots(1, len(alphas), figsize=(6.2 * len(alphas), 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    order = list(MODELS)[::-1]
    h = 0.36
    for ax, a in zip(axes, alphas):
        r = rejection.xs(a, level="alpha").reindex(order)
        y = np.arange(len(order))
        b1 = ax.barh(y + h / 2, r.iloc[:, 0], height=h, color=BLUE)
        b2 = ax.barh(y - h / 2, r.iloc[:, 1], height=h, color=ORANGE)
        for yy, v1, v2 in zip(y, r.iloc[:, 0], r.iloc[:, 1]):
            ax.text(v1 + 1, yy + h / 2, f"{v1:.0f}", va="center", fontsize=7, color=MUTED)
            ax.text(v2 + 1, yy - h / 2, f"{v2:.0f}", va="center", fontsize=7, color=MUTED)
        ax.axvline(5, color=INK, lw=0.8, ls="--")
        ax.set_xlim(0, 112)
        ax.set_xlabel("% de carteras rechazadas")
        ax.set_title(f"VaR {int(a * 100)} %", loc="left", fontsize=10, fontweight="bold", color=INK)
        _style(ax, grid="x")
    axes[0].set_yticks(range(len(order)), [MODEL_LABELS[m] for m in order], fontsize=8)
    axes[-1].legend([Patch(color=BLUE), Patch(color=ORANGE)], ["Kupiec", "Christoffersen (CC)"], frameon=False,
                    fontsize=8, loc="lower right")
    fig.suptitle("¿En cuántas de las 100 carteras aleatorias se rechaza cada modelo? (línea = 5 %, lo que daría el azar)",
                 x=0.01, ha="left", fontsize=9.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


def plot_coverage_heatmap(cov_by_port: dict, vmax: float = 10.0):
    """Mapa de calor modelos × periodos de crisis: tasa de excepciones (%); esperado 1 %."""
    cmap = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cfe2f8", "#257de0", "#0b3a73"])
    n = len(cov_by_port)
    fig, axes = plt.subplots(1, n, figsize=(7.2 * n, 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (name, df) in zip(axes, cov_by_port.items()):
        d = df.drop(columns=[c for c in df.columns if "Esperada" in c])
        im = ax.imshow(d.to_numpy(dtype=float), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                v = d.iat[i, j]
                ax.text(j, i, "–" if not np.isfinite(v) else f"{v:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if v > vmax * 0.55 else INK)
        ax.set_xticks(range(d.shape[1]), [c.split(" (")[0] for c in d.columns], rotation=25, ha="right", fontsize=8)
        ax.set_yticks(range(d.shape[0]), d.index, fontsize=8)
        ax.set_title(_short(name), loc="left", fontsize=10, fontweight="bold", color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("Tasa de excepciones del VaR 99 % por periodo (esperado: 1 %; más oscuro = peor)",
                 x=0.01, ha="left", fontsize=9.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


# -------------------------------------------------------------- 3. coberturas ---
def plot_hedge_paths(hedge_res: dict, labels: dict, book: pd.Series,
                     show=("none", "dv01", "pca3", "pca3r", "minvar"), gross_show=("pca3", "pca3r", "minvar")):
    """Volatilidad móvil del P&L cubierto y DV01 bruto que exige cada cobertura."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.2))
    ax = axes[0]
    for m in show:
        r = hedge_res[m].pnl_hedged.rolling(63).std()
        ax.plot(r.index, r, color=HEDGE_COLORS[m], lw=1.2)
        ax.text(r.index[-1], r.dropna().iloc[-1], " " + HEDGE_SHORT[m], color=HEDGE_COLORS[m], fontsize=7.5,
                va="center")
    ax.set_yscale("log")
    _plain(ax)
    ax.set_ylabel("EUR/día")
    ax.set_xlim(right=hedge_res[show[0]].pnl_hedged.index[-1] + pd.Timedelta(days=900))
    _style(ax)
    _title(ax, "Volatilidad móvil (63 d) del P&L, neto de costes")
    ax = axes[1]
    for m in gross_show:
        g = hedge_res[m].hedge_dv01.abs().sum(axis=1)
        ax.plot(g.index, g.where(g > 0), color=HEDGE_COLORS[m], lw=1.0)
        ax.text(g.index[-1], max(g.iloc[-1], 1), " " + HEDGE_SHORT[m], color=HEDGE_COLORS[m], fontsize=7.5,
                va="center")
    ax.axhline(book.abs().sum(), color=INK, lw=0.8, ls="--")
    ax.text(0.01, book.abs().sum() * 1.15, "DV01 bruto de la cartera", fontsize=7.5, color=INK,
            transform=ax.get_yaxis_transform())
    ax.set_yscale("log")
    _plain(ax)
    ax.set_ylabel("EUR/bp")
    ax.set_xlim(right=g.index[-1] + pd.Timedelta(days=900))
    _style(ax)
    _title(ax, "DV01 bruto de la cobertura: ¿se dispara?")
    fig.tight_layout()
    return fig


def plot_hedge_effectiveness(summary: pd.DataFrame, labels: dict, methods=None, title=None):
    """Mapa de calor de efectividad de cobertura (% de varianza eliminada) total y por periodo."""
    methods = methods or [m for m in ("dv01", "pca1", "pca2", "pca3", "pca3r", "pca3w", "minvar") if m in summary.index]
    cols = ["Efectividad_%"] + [c for c in summary.columns if c.startswith("Efect._")]
    d = summary.loc[methods, cols]
    cmap = LinearSegmentedColormap.from_list("rb", [RED, "#f6f6f6", BLUE])
    fig, ax = plt.subplots(figsize=(1.3 * len(cols) + 4.5, 0.55 * len(methods) + 1.6))
    ax.imshow(np.clip(d.to_numpy(dtype=float), -100, 100), cmap=cmap, norm=TwoSlopeNorm(0, -100, 100), aspect="auto")
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            v = d.iat[i, j]
            ax.text(j, i, f"{v:,.0f}" if abs(v) >= 100 else f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 70 else INK)
    names = ["Total"] + [c.replace("Efect._", "").replace("_%", "").split(" (")[0] for c in cols[1:]]
    ax.set_xticks(range(len(cols)), names, rotation=20, ha="right", fontsize=8)
    ax.set_yticks(range(len(methods)), [labels[m] for m in methods], fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title((title + ": e" if title else "E") + "fectividad de la cobertura (% de varianza eliminada; azul = bien, "
                 "rojo = empeora; color acotado a ±100)", loc="left", fontsize=9.5, fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def plot_hedge_tradeoff(summary: pd.DataFrame, labels: dict, methods=None):
    """Riesgo residual frente a coste y rotación (escala log): qué se paga por cada reducción de riesgo."""
    methods = methods or [m for m in ("dv01", "pca1", "pca2", "pca3", "pca3r", "pca3w", "minvar") if m in summary.index]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for ax, col, lab in zip(axes, ("Coste_total_EUR", "Rotación_DV01"), ("Coste de transacción (EUR)", "Rotación de DV01")):
        for m in methods:
            x, y = summary.loc[m, "Vol_diaria_EUR"], summary.loc[m, col]
            ax.scatter(x, y, s=70, color=HEDGE_COLORS[m], edgecolor="white", lw=1.5, zorder=3)
            ax.annotate(HEDGE_SHORT[m], (x, y), xytext=(6, 5), textcoords="offset points", fontsize=7.5,
                        color=INK)
        ax.set_xscale("log")
        ax.set_yscale("log")
        _plain(ax, "x")
        _plain(ax)
        ax.set_xlabel("Volatilidad diaria del P&L cubierto (EUR) → peor")
        ax.set_ylabel(lab + " → peor")
        _style(ax, grid="both")
    _title(axes[0], "Riesgo residual y coste", "Lo deseable está abajo a la izquierda")
    _title(axes[1], "Riesgo residual y rotación")
    fig.tight_layout()
    return fig


def plot_conditioning(hedge_res: dict, labels: dict):
    """Número de condición del sistema PCA y DV01 de cobertura que exige (exacta vs regularizada)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    ax = axes[0]
    for m in ("pca3", "pca3r"):
        c = hedge_res[m].cond
        ax.plot(c.index, c, color=HEDGE_COLORS[m], lw=0.9, label=HEDGE_SHORT[m])
    ax.set_yscale("log")
    _plain(ax)
    ax.set_ylabel("nº de condición de A")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    _title(ax, "Cuando el sistema se vuelve casi singular", "Número de condición a lo largo del tiempo")
    ax = axes[1]
    for m in ("pca3", "pca3r"):
        r = hedge_res[m]
        g = r.hedge_dv01.abs().sum(axis=1)
        ax.scatter(r.cond, g.where(g > 0), s=5, color=HEDGE_COLORS[m], alpha=0.35, label=HEDGE_SHORT[m])
    ax.set_xscale("log")
    ax.set_yscale("log")
    _plain(ax, "x")
    _plain(ax)
    ax.set_xlabel("nº de condición de A")
    ax.set_ylabel("DV01 bruto de la cobertura (EUR/bp)")
    _style(ax, grid="both")
    _title(ax, "Mal condicionamiento: posiciones enormes", "Cada punto es un día")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------- 4. estrés ---
def plot_stress(curves: pd.DataFrame, scen_pnl: pd.Series, hist: pd.DataFrame, reverse: pd.DataFrame):
    """Cuatro paneles: formas de los shocks, P&L por escenario, P&L histórico y estrés inverso."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    ax = axes[0, 0]
    x = np.arange(curves.shape[1])
    for name, row in curves.iterrows():
        if "±" in name:
            continue
        for k, c in zip(("Nivel", "Pendiente", "Curvatura"), (BLUE, ORANGE, AQUA)):
            if name.startswith(k) and (name.endswith("+3σ") or name.endswith("-3σ")):
                ax.plot(x, row.to_numpy(), color=c, lw=1.8, ls="-" if name.endswith("+3σ") else "--")
    ax.set_xticks(x, curves.columns, fontsize=8)
    ax.axhline(0, color="#999", lw=0.6)
    ax.set_ylabel("bps")
    ax.legend([plt.Line2D([], [], color=c, lw=2) for c in (BLUE, ORANGE, AQUA)] +
              [plt.Line2D([], [], color=DGREY, ls="-"), plt.Line2D([], [], color=DGREY, ls="--")],
              ["Nivel", "Pendiente", "Curvatura", "+3σ", "−3σ"], frameon=False, fontsize=8, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.1))
    _style(ax)
    _title(ax, "Forma de los escenarios de ±3σ", "Un solo factor cada vez")
    ax = axes[0, 1]
    s = scen_pnl.sort_values()
    ax.barh(range(len(s)), s / 1e3, color=[BLUE if v >= 0 else RED for v in s], height=0.65)
    ax.set_yticks(range(len(s)), s.index, fontsize=7.5)
    ax.axvline(0, color="#999", lw=0.6)
    ax.set_xlabel("P&L (miles EUR)")
    _style(ax, grid="x")
    _title(ax, "P&L de la cartera por escenario PCA")
    ax = axes[1, 0]
    h = hist["P&L acumulado (EUR)"]
    ax.barh(range(len(h)), h / 1e6, color=[BLUE if v >= 0 else RED for v in h], height=0.6)
    ax.set_yticks(range(len(h)), [i.split(" (")[0] for i in h.index], fontsize=8)
    ax.axvline(0, color="#999", lw=0.6)
    ax.set_xlabel("P&L acumulado (millones EUR)")
    _style(ax, grid="x")
    _title(ax, "Si se repitiera la historia", "Movimientos acumulados de cada periodo sobre la cartera actual")
    ax = axes[1, 1]
    r = reverse["σ-shocks hasta la pérdida"].replace(np.inf, np.nan)
    ax.barh(range(len(r)), r, color=[BLUE, ORANGE, AQUA][: len(r)], height=0.55)
    for i, v in enumerate(r):
        ax.text(v, i, f" {v:.1f}σ", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(r)), reverse.index, fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlabel("nº de σ del factor hasta perder 500.000 EUR (log)")
    _style(ax, grid="x")
    _title(ax, "Estrés inverso", "Cuanto más largo, más protegida está la cartera frente a ese factor")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------ 5. risk targeting ---
def plot_risk_targeting(rt: pd.DataFrame, target: float):
    """Volatilidad realizada, escala de la posición, P&L acumulado y drawdown: estática vs gestionada."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.4))
    cols = {"pnl_static": ("Estática", GREY), "pnl_managed": ("Gestionada", BLUE)}
    ax = axes[0, 0]
    for c, (lab, col) in cols.items():
        v = rt[c].rolling(63).std()
        ax.plot(v.index, v, color=col, lw=1.2, label=lab)
    ax.axhline(target, color=INK, lw=0.8, ls="--")
    ax.text(rt.index[0], target * 1.04, "objetivo", fontsize=7.5)
    ax.set_ylabel("EUR/día")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    _title(ax, "Volatilidad móvil (63 d)")
    ax = axes[0, 1]
    ax.plot(rt.index, rt["scale"], color=BLUE, lw=0.9)
    ax.axhline(3.0, color=RED, lw=0.7, ls=":")
    ax.text(rt.index[0], 3.05, "tope 3×", fontsize=7.5, color=RED)
    _style(ax)
    _title(ax, "Tamaño de la posición (escala)", "Se reduce en las crisis y crece en la calma")
    ax = axes[1, 0]
    for c, (lab, col) in cols.items():
        eq = rt[c].cumsum() / 1e6
        ax.plot(eq.index, eq, color=col, lw=1.3)
    ax.set_ylabel("millones EUR")
    _style(ax)
    _title(ax, "P&L acumulado")
    ax = axes[1, 1]
    for c, (lab, col) in cols.items():
        eq = rt[c].cumsum()
        dd = (eq - eq.cummax()) / 1e6
        ax.fill_between(dd.index, dd, 0, color=col, alpha=0.45 if c == "pnl_managed" else 0.35, lw=0)
    ax.set_ylabel("millones EUR")
    _style(ax)
    _title(ax, "Drawdown")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------- 6. Monte Carlo ---
def plot_power_curves(n_oos: int, kupiec_power, independence_power, observed=None):
    """Potencia de Kupiec frente a la tasa real de excepciones y potencia del test de independencia."""
    observed = observed or {"FHS (1,14 %)": 0.0114, "Gaussianos (1,85 %)": 0.0185}
    rates = np.round(np.linspace(0.01, 0.025, 13), 5)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    ax = axes[0]
    for n, c, lab in ((250, VIOLET, "N = 250 (1 año)"), (504, ORANGE, "N = 504 (2 años)"),
                      (n_oos, BLUE, f"N = {n_oos:,} (muestra completa)")):
        p = kupiec_power(n, 0.01, rates, n_sim=3000)
        ax.plot(100 * rates, p.to_numpy(), color=c, lw=2)
        ax.text(100 * rates[-1] + 0.02, p.to_numpy()[-1], lab, color=c, fontsize=7.5, va="center")
    for lab, q in observed.items():
        ax.axvline(100 * q, color=DGREY, lw=0.8, ls=":")
        ax.text(100 * q, 103, lab, fontsize=7.5, color=MUTED, ha="center")
    ax.axhline(5, color=INK, lw=0.7, ls="--")
    ax.set_xlim(0.95, 3.2)
    ax.set_ylim(0, 112)
    ax.set_xlabel("tasa real de excepciones (%) — el VaR nominal es 1 %")
    ax.set_ylabel("% de veces que Kupiec rechaza")
    _style(ax)
    _title(ax, "Potencia del contraste de Kupiec")
    ax = axes[1]
    grid = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10]
    p = independence_power(n_oos, 0.01, grid, n_sim=1000)
    ax.plot(100 * np.array(grid), p.to_numpy(), color=BLUE, lw=2, marker="o", ms=4)
    ax.axhline(5, color=INK, lw=0.7, ls="--")
    ax.set_xlabel("P(excepción hoy | excepción ayer) en % — 1 % = independencia")
    ax.set_ylabel("% de veces que se rechaza")
    ax.set_ylim(0, 105)
    _style(ax)
    _title(ax, "Potencia del contraste de independencia", f"N = {n_oos:,}")
    fig.tight_layout()
    return fig
