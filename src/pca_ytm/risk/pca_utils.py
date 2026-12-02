"""PCA de ventana móvil con signos y orden estables (utilidad del módulo de riesgo)."""

from __future__ import annotations

import numpy as np

__all__ = ["pca_loadings"]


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


def pca_loadings(window: np.ndarray, K: int, V_prev: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Media y *loadings* (p x K) del PCA de covarianza de window (T x p).

    Sin V_prev los signos siguen una plantilla (nivel +, pendiente + hacia el largo, curvatura + en el
    vientre). Con V_prev (recalibración anterior) se empareja cada componente con el más parecido y se
    alinea el signo, de modo que PC1/PC2/PC3 conservan su identidad entre recalibraciones.
    """
    mu = window.mean(axis=0)
    w, v = np.linalg.eigh(np.cov(window, rowvar=False))
    v = v[:, np.argsort(w)[::-1]]
    cand = v[:, : K + 2]
    if V_prev is None:
        return mu, _template_signs(cand[:, :K])
    V = np.empty((window.shape[1], K))
    free = list(range(cand.shape[1]))
    for k in range(K):
        dots = [abs(cand[:, j] @ V_prev[:, k]) for j in free]
        j = free.pop(int(np.argmax(dots)))
        V[:, k] = cand[:, j] * (1.0 if cand[:, j] @ V_prev[:, k] >= 0 else -1.0)
    return mu, V
