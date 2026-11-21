"""Diagnostics, factor proxy validation, and cross-regime structural comparisons."""

import numpy as np
import pandas as pd

from pca_ytm.curve.transformations import compute_curve_spreads
from pca_ytm.pca.decomposition import PCAResult, reconstruct_from_pca


def compute_reconstruction_metrics(
    df_original: pd.DataFrame,
    result: PCAResult,
    k_values: tuple[int, ...] = (1, 2, 3),
) -> pd.DataFrame:
    """Compute per-tenor and overall RMSE, MAE, and R2 for top-k PCA reconstructions."""
    df_orig = df_original.loc[result.scores.index, result.tenors]
    orig_arr = df_orig.to_numpy(dtype=float)
    centered_orig = orig_arr - orig_arr.mean(axis=0, keepdims=True)
    total_ss = float(np.sum(centered_orig**2))

    summary = pd.DataFrame(index=[*result.tenors, "Overall"])
    summary.index.name = "Tenor"

    for k in k_values:
        recon = reconstruct_from_pca(result, n_components=k)
        err = df_orig - recon
        err_arr = err.to_numpy(dtype=float)

        rmse_per_tenor = np.sqrt((err**2).mean(axis=0))
        mae_per_tenor = err.abs().mean(axis=0)
        ss_res_tenor = (err**2).sum(axis=0)
        ss_tot_tenor = ((df_orig - df_orig.mean(axis=0)) ** 2).sum(axis=0)
        r2_per_tenor = 1.0 - (ss_res_tenor / ss_tot_tenor.replace(0.0, np.nan))

        overall_rmse = float(np.sqrt(np.mean(err_arr**2)))
        overall_mae = float(np.mean(np.abs(err_arr)))
        overall_r2 = 1.0 - float(np.sum(err_arr**2)) / total_ss if total_ss > 0.0 else np.nan

        summary[f"RMSE_{k}PC"] = list(rmse_per_tenor.values) + [overall_rmse]
        summary[f"MAE_{k}PC"] = list(mae_per_tenor.values) + [overall_mae]
        summary[f"R2_{k}PC"] = list(r2_per_tenor.values) + [overall_r2]

    return summary


def compute_factor_proxy_correlations(
    result: PCAResult,
    df_wide_levels: pd.DataFrame,
    n_components: int = 3,
) -> pd.DataFrame:
    """Correlate PCA factor scores with empirical level, slope, and butterfly proxies."""
    proxies = compute_curve_spreads(df_wide_levels, scale_bps=True)
    if result.input_type == "changes":
        proxies = proxies.diff().dropna(how="any")
        for col in ("Level_10Y", "Mean_Curve"):
            if col in proxies.columns:
                proxies[col] = proxies[col] * 100.0

    common_idx = result.scores.index.intersection(proxies.index)
    pc_cols = list(result.scores.columns[:n_components])
    scores_aligned = result.scores.loc[common_idx, pc_cols]
    proxies_aligned = proxies.loc[common_idx]

    corr_table = pd.DataFrame(index=proxies_aligned.columns, columns=pc_cols, dtype=float)
    corr_table.index.name = "Curve_Proxy"
    for proxy_col in proxies_aligned.columns:
        for pc_col in pc_cols:
            corr_table.loc[proxy_col, pc_col] = float(
                proxies_aligned[proxy_col].corr(scores_aligned[pc_col])
            )

    return corr_table


def build_variance_comparison_table(
    regime_results: dict[str, PCAResult],
    top_k: int = 4,
) -> pd.DataFrame:
    """Summarize explained variance percentages and total variance across regimes."""
    rows: list[dict[str, object]] = []
    for label, res in regime_results.items():
        row: dict[str, object] = {
            "Regime": label,
            "Obs": res.n_obs,
            "Matrix": res.matrix_type,
        }
        n_avail = len(res.explained_variance_ratio)
        for i in range(1, min(top_k, n_avail) + 1):
            pc = f"PC{i}"
            row[f"{pc}_Var(%)"] = 100.0 * float(res.explained_variance_ratio[pc])
        if n_avail >= 2:
            row["Cum_PC1_PC2(%)"] = 100.0 * float(res.cumulative_variance_ratio["PC2"])
        if n_avail >= 3:
            row["Cum_PC1_PC3(%)"] = 100.0 * float(res.cumulative_variance_ratio["PC3"])
        row["Total_Variance"] = float(res.eigenvalues.sum())
        rows.append(row)

    return pd.DataFrame(rows).set_index("Regime")


def compute_loading_similarity(
    result_a: PCAResult,
    result_b: PCAResult,
    n_components: int = 3,
) -> dict[str, float]:
    """Compute per-component cosine similarities, principal angles, and Krzanowski S."""
    common_tenors = [t for t in result_a.tenors if t in result_b.tenors]
    k = min(n_components, result_a.loadings.shape[1], result_b.loadings.shape[1])

    u_a = result_a.loadings.loc[common_tenors].iloc[:, :k].to_numpy(dtype=float)
    u_b = result_b.loadings.loc[common_tenors].iloc[:, :k].to_numpy(dtype=float)

    metrics: dict[str, float] = {}
    for idx in range(k):
        pc = f"PC{idx + 1}"
        norm_a = np.linalg.norm(u_a[:, idx])
        norm_b = np.linalg.norm(u_b[:, idx])
        denom = norm_a * norm_b
        cos_val = float(np.dot(u_a[:, idx], u_b[:, idx]) / denom) if denom > 0.0 else 0.0
        metrics[f"Cos_{pc}"] = cos_val

    svdvals = np.linalg.svd(u_a.T @ u_b, compute_uv=False)
    svdvals = np.clip(svdvals, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(svdvals))

    metrics["Max_Principal_Angle_Deg"] = float(np.max(angles_deg))
    metrics["Mean_Principal_Angle_Deg"] = float(np.mean(angles_deg))
    metrics["Krzanowski_S"] = float(np.mean(svdvals**2))
    return metrics


def build_regime_similarity_table(
    regime_results: dict[str, PCAResult],
    reference_key: str = "Full Sample (2004-Present)",
    n_components: int = 3,
) -> pd.DataFrame:
    """Compare each regime's loading subspace against the reference regime."""
    if reference_key not in regime_results:
        reference_key = next(iter(regime_results))
    ref_result = regime_results[reference_key]

    rows: list[dict[str, object]] = []
    for label, res in regime_results.items():
        sim = compute_loading_similarity(ref_result, res, n_components=n_components)
        rows.append({"Regime": label, **sim})

    return pd.DataFrame(rows).set_index("Regime")


def compute_cross_regime_reconstruction_error(
    regimes_data: dict[str, pd.DataFrame],
    regime_results: dict[str, PCAResult],
    reference_key: str = "Full Sample (2004-Present)",
    n_components: int = 3,
) -> pd.DataFrame:
    """Measure reconstruction penalty when applying Full Sample loadings to each sub-regime."""
    if reference_key not in regime_results:
        reference_key = next(iter(regime_results))
    ref_res = regime_results[reference_key]
    u_ref = ref_res.loadings.iloc[:, :n_components].to_numpy(dtype=float)

    rows: list[dict[str, object]] = []
    for label, reg_res in regime_results.items():
        df_reg = regimes_data[label].loc[reg_res.scores.index, reg_res.tenors]
        orig_arr = df_reg.to_numpy(dtype=float)
        centered = orig_arr - orig_arr.mean(axis=0, keepdims=True)
        total_ss = float(np.sum(centered**2))

        in_recon = reconstruct_from_pca(reg_res, n_components=n_components).to_numpy(dtype=float)
        in_err = orig_arr - in_recon
        in_rmse = float(np.sqrt(np.mean(in_err**2)))
        in_r2 = 1.0 - float(np.sum(in_err**2)) / total_ss if total_ss > 0.0 else np.nan

        x_reg_scaled = (orig_arr - reg_res.mean.to_numpy(dtype=float)) / reg_res.scale.to_numpy(
            dtype=float
        )
        x_hat_ref_scaled = (x_reg_scaled @ u_ref) @ u_ref.T
        x_hat_ref = x_hat_ref_scaled * reg_res.scale.to_numpy(
            dtype=float
        ) + reg_res.mean.to_numpy(dtype=float)
        ref_err = orig_arr - x_hat_ref
        ref_rmse = float(np.sqrt(np.mean(ref_err**2)))
        ref_r2 = 1.0 - float(np.sum(ref_err**2)) / total_ss if total_ss > 0.0 else np.nan

        penalty = ref_rmse - in_rmse
        penalty_pct = (100.0 * penalty / in_rmse) if in_rmse > 0.0 else 0.0

        rows.append(
            {
                "Regime": label,
                "In_Regime_RMSE": in_rmse,
                "Full_Sample_Loadings_RMSE": ref_rmse,
                "RMSE_Penalty": penalty,
                "RMSE_Penalty_Pct": penalty_pct,
                "In_Regime_R2": in_r2,
                "Full_Sample_Loadings_R2": ref_r2,
            }
        )

    return pd.DataFrame(rows).set_index("Regime")
