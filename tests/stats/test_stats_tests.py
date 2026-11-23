import numpy as np
import pandas as pd
import pytest

from pca_ytm.stats import (
    adf_kpss_table,
    bartlett_sphericity,
    block_bootstrap_pca,
    kmo_measure,
    ljung_box_squared_scores,
    normality_table,
    parallel_analysis,
    stationarity_by_regime,
)

TENORS = ["3M", "1Y", "2Y", "5Y", "10Y", "30Y"]


@pytest.fixture(scope="module")
def sim():
    """Curva simulada: 3 factores + ruido, en niveles (suma acumulada)."""
    rng = np.random.default_rng(1)
    T, p = 3000, len(TENORS)
    m = np.arange(p)
    z = (m - m.mean()) / m.std()
    Q, _ = np.linalg.qr(np.column_stack([np.ones(p), z, z**2]))  # nivel/pendiente/curvatura ortogonales
    L = Q * np.sqrt(p)
    f = rng.standard_normal((T, 3)) * np.array([5.0, 4.0, 4.0])
    chg = f @ L.T + 0.3 * rng.standard_normal((T, p))
    idx = pd.bdate_range("2010-01-01", periods=T)
    changes = pd.DataFrame(chg, index=idx, columns=TENORS)
    levels = changes.cumsum()
    return levels, changes


def test_adf_levels_vs_changes(sim):
    levels, changes = sim
    lv = adf_kpss_table(levels)
    ch = adf_kpss_table(changes)
    # I(1): ADF tiene tamaño nominal 5 %, así que algún vencimiento puede rechazar por azar
    assert (lv["ADF_p"] > 0.05).sum() >= len(TENORS) - 2
    assert (ch["ADF_p"] < 0.01).all()          # I(0): rechaza
    assert (ch["Conclusión"] == "Estacionaria").all()
    assert (lv["Conclusión"] == "Raíz unitaria").sum() >= len(TENORS) - 2


def test_stationarity_by_regime(sim):
    levels, changes = sim
    out = stationarity_by_regime({"A": levels}, {"A": changes})
    assert out.loc["A", "Diferencias: no rechaza H0"] == 0
    assert out.loc["A", "Niveles: no rechaza H0 (I(1))"] >= len(TENORS) - 2


def test_bartlett_rejects_factor_data_not_noise(sim):
    _, changes = sim
    b = bartlett_sphericity(changes)
    assert b["p_valor"] < 1e-10 and b["gl"] == 15
    noise = pd.DataFrame(np.random.default_rng(5).standard_normal((3000, 6)))
    assert bartlett_sphericity(noise)["p_valor"] > 0.01


def test_bartlett_matches_closed_form(sim):
    _, changes = sim
    R = np.corrcoef(changes.to_numpy(), rowvar=False)
    n, p = changes.shape
    expected = -(n - 1 - (2 * p + 5) / 6) * np.log(np.linalg.det(R))
    assert bartlett_sphericity(changes)["chi2"] == pytest.approx(expected, rel=1e-9)


def test_kmo_ranges(sim):
    _, changes = sim
    k, per = kmo_measure(changes)
    assert 0.5 < k <= 1 and ((per > 0) & (per <= 1)).all()
    noise = pd.DataFrame(np.random.default_rng(5).standard_normal((3000, 6)))
    assert kmo_measure(noise)[0] < k


def test_parallel_analysis_finds_three(sim):
    _, changes = sim
    pa = parallel_analysis(changes, n_iter=100, seed=2)
    assert pa["retiene_Horn"].sum() == 3
    assert not pa["retiene_Horn"].iloc[-1]


def test_normality_flags_heavy_tails():
    x = pd.DataFrame({"a": np.random.default_rng(0).standard_t(3, 5000)})
    assert normality_table(x).loc["a", "JB_p"] < 1e-6


def test_ljung_box_detects_arch():
    rng = np.random.default_rng(3)
    n = 4000
    e = rng.standard_normal(n)
    h = np.ones(n)
    y = np.zeros(n)
    for t in range(1, n):
        h[t] = 0.1 + 0.85 * h[t - 1] * 0 + 0.8 * y[t - 1] ** 2
        y[t] = np.sqrt(h[t]) * e[t]
    out = ljung_box_squared_scores(pd.DataFrame({"PC1": y}))
    assert (out["LB_p"] < 0.01).all()


def test_block_bootstrap_shapes_and_coverage(sim):
    _, changes = sim
    evr, load = block_bootstrap_pca(changes, n_boot=100, block_size=20, seed=0)
    assert list(evr.index) == ["PC1", "PC2", "PC3"]
    assert ((evr["lo"] <= evr["estimación"]) & (evr["estimación"] <= evr["hi"])).all()
    assert load.shape == (len(TENORS), 9)
    assert (load[("PC1", "lo")] <= load[("PC1", "hi")]).all()
