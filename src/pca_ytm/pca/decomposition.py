"""Core eigendecomposition, sign alignment, and reconstruction for yield curve PCA."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

SHORT_TENORS = ("3M", "6M", "1Y", "2Y")
BELLY_TENORS = ("2Y", "3Y", "5Y", "7Y")
LONG_TENORS = ("10Y", "15Y", "20Y", "30Y")
WING_SHORT_TENORS = ("3M", "6M")
WING_LONG_TENORS = ("20Y", "30Y")


@dataclass
class PCAResult:
    """Container for fitted PCA outputs, loadings, scores, and metadata."""

    name: str
    input_type: str
    matrix_type: str
    tenors: list[str]
    n_obs: int
    mean: pd.Series
    scale: pd.Series
    cov_matrix: pd.DataFrame
    eigenvalues: pd.Series
    explained_variance_ratio: pd.Series
    cumulative_variance_ratio: pd.Series
    loadings: pd.DataFrame
    scores: pd.DataFrame


def _canonical_sign(col_name: str, vec: pd.Series) -> float:
    """Determine sign multiplier (+1.0 or -1.0) using fixed-income factor conventions."""
    tenors = list(vec.index)
    n = len(tenors)

    if col_name == "PC1":
        metric = float(vec.mean())
    elif col_name == "PC2":
        long_cols = [t for t in LONG_TENORS if t in tenors] or tenors[max(1, 2 * n // 3) :]
        short_cols = [t for t in SHORT_TENORS if t in tenors] or tenors[: max(1, n // 3)]
        metric = float(vec.loc[long_cols].mean() - vec.loc[short_cols].mean())
    elif col_name == "PC3":
        belly_cols = [t for t in BELLY_TENORS if t in tenors] or tenors[
            max(1, n // 3) : max(2, 2 * n // 3)
        ]
        wing_short = [t for t in WING_SHORT_TENORS if t in tenors] or tenors[: max(1, n // 4)]
        wing_long = [t for t in WING_LONG_TENORS if t in tenors] or tenors[max(1, 3 * n // 4) :]
        wings_mean = 0.5 * (float(vec.loc[wing_short].mean()) + float(vec.loc[wing_long].mean()))
        metric = float(vec.loc[belly_cols].mean()) - wings_mean
    else:
        max_idx = int(np.argmax(np.abs(vec.to_numpy())))
        metric = float(vec.iloc[max_idx])

    return -1.0 if metric < 0.0 else 1.0


def align_loading_signs(
    loadings: pd.DataFrame,
    scores: pd.DataFrame,
    reference_loadings: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align eigenvector loading signs consistently while keeping scores @ loadings.T invariant."""
    aligned_loadings = loadings.copy()
    aligned_scores = scores.copy()

    for col in aligned_loadings.columns:
        if reference_loadings is not None and col in reference_loadings.columns:
            common = aligned_loadings.index.intersection(reference_loadings.index)
            dot = float(
                np.dot(
                    aligned_loadings.loc[common, col].to_numpy(),
                    reference_loadings.loc[common, col].to_numpy(),
                )
            )
            sign = -1.0 if dot < 0.0 else 1.0
        else:
            sign = _canonical_sign(col, aligned_loadings[col])

        if sign < 0.0:
            aligned_loadings[col] *= -1.0
            aligned_scores[col] *= -1.0

    return aligned_loadings, aligned_scores


def fit_pca(
    df: pd.DataFrame,
    n_components: int | None = None,
    scale: bool = False,
    name: str = "Full Sample",
    input_type: str = "changes",
    reference_loadings: pd.DataFrame | None = None,
) -> PCAResult:
    """Fit PCA on a date x maturity matrix via symmetric eigendecomposition."""
    clean_df = df.dropna(how="any").copy()
    if len(clean_df) < 2 or clean_df.shape[1] < 1:
        raise ValueError("PCA requires at least 2 observations and 1 maturity column.")

    tenors = list(clean_df.columns)
    n_obs, n_features = clean_df.shape

    mean = clean_df.mean(axis=0)
    if scale:
        std = clean_df.std(axis=0, ddof=1)
        if (std == 0.0).any():
            raise ValueError("Cannot perform correlation PCA with zero-variance columns.")
        matrix_type = "correlation"
    else:
        std = pd.Series(1.0, index=tenors, dtype=float)
        matrix_type = "covariance"

    x_centered = (clean_df - mean) / std
    x_mat = x_centered.to_numpy(dtype=float)

    cov_mat = (x_mat.T @ x_mat) / float(n_obs - 1)
    cov_df = pd.DataFrame(cov_mat, index=tenors, columns=tenors)

    eigvals, eigvecs = np.linalg.eigh(cov_mat)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    total_var = float(eigvals.sum())
    if total_var > 0.0:
        explained_ratio = eigvals / total_var
    else:
        explained_ratio = np.zeros_like(eigvals)
    cum_ratio = np.cumsum(explained_ratio)

    pc_names = [f"PC{i + 1}" for i in range(n_features)]
    loadings_df = pd.DataFrame(eigvecs, index=tenors, columns=pc_names)
    scores_df = pd.DataFrame(x_mat @ eigvecs, index=clean_df.index, columns=pc_names)

    loadings_df, scores_df = align_loading_signs(
        loadings_df,
        scores_df,
        reference_loadings=reference_loadings,
    )

    k = n_features if n_components is None else min(n_components, n_features)
    selected_pcs = pc_names[:k]

    return PCAResult(
        name=name,
        input_type=input_type,
        matrix_type=matrix_type,
        tenors=tenors,
        n_obs=n_obs,
        mean=mean,
        scale=std,
        cov_matrix=cov_df,
        eigenvalues=pd.Series(eigvals[:k], index=selected_pcs, name="eigenvalue"),
        explained_variance_ratio=pd.Series(
            explained_ratio[:k], index=selected_pcs, name="explained_variance_ratio"
        ),
        cumulative_variance_ratio=pd.Series(
            cum_ratio[:k], index=selected_pcs, name="cumulative_variance_ratio"
        ),
        loadings=loadings_df[selected_pcs],
        scores=scores_df[selected_pcs],
    )


def reconstruct_from_pca(result: PCAResult, n_components: int = 3) -> pd.DataFrame:
    """Reconstruct the original input matrix using the top k principal components."""
    k = min(n_components, result.loadings.shape[1])
    scores_k = result.scores.iloc[:, :k].to_numpy(dtype=float)
    loadings_k = result.loadings.iloc[:, :k].to_numpy(dtype=float)
    x_hat_scaled = scores_k @ loadings_k.T
    x_hat = x_hat_scaled * result.scale.to_numpy(dtype=float) + result.mean.to_numpy(dtype=float)
    return pd.DataFrame(x_hat, index=result.scores.index, columns=result.tenors)
