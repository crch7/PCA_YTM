"""ROBPCA (Hubert, Rousseeuw & Vanden Branden, 2005), rolling stability, and stress-window evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from sklearn.covariance import MinCovDet

from pca_ytm.curve.construction import split_by_stress_periods
from pca_ytm.pca.decomposition import PCAResult, align_loading_signs, fit_pca
from pca_ytm.pca.diagnostics import compute_loading_similarity
from pca_ytm.pca.model import YieldCurvePCA

_MAD_CONSISTENCY_CONSTANT = 0.6744897501960817


def _stahel_donoho_outlyingness(
    values: np.ndarray,
    n_directions: int = 250,
    random_state: int = 42,
) -> np.ndarray:
    """Compute orthogonally equivariant Stahel-Donoho outlyingness via pairwise directions."""
    n_obs, n_features = values.shape
    rng = np.random.default_rng(random_state)

    if n_directions > 0 and n_obs >= 2:
        n_cand = min(n_directions * 3, max(n_directions, n_obs * 2))
        idx_a = rng.integers(0, n_obs, size=n_cand)
        idx_b = rng.integers(0, n_obs, size=n_cand)
        diffs = values[idx_a] - values[idx_b]
        norms = np.linalg.norm(diffs, axis=1)
        valid = norms > 1e-12
        if np.any(valid):
            basis = diffs[valid][:n_directions] / norms[valid][:n_directions, None]
        else:
            basis = np.eye(n_features, dtype=float)
    else:
        basis = np.eye(n_features, dtype=float)

    proj = values @ basis.T
    med = np.median(proj, axis=0)
    mad = np.median(np.abs(proj - med), axis=0) / _MAD_CONSISTENCY_CONSTANT

    keep = mad > 1e-12
    if not np.any(keep):
        return np.linalg.norm(values - np.median(values, axis=0), axis=1)

    z_proj = np.abs(proj[:, keep] - med[keep]) / mad[keep]
    return np.max(z_proj, axis=1)


def _wilson_hilferty_cutoff(od_values: np.ndarray, quantile: float = 0.975) -> float:
    """Compute the robust Wilson-Hilferty cutoff on orthogonal distances."""
    w = np.power(np.maximum(od_values, 0.0), 2.0 / 3.0)
    med_w = float(np.median(w))
    mad_w = float(np.median(np.abs(w - med_w))) / _MAD_CONSISTENCY_CONSTANT
    if mad_w <= 1e-12:
        mad_w = float(np.std(w, ddof=1)) if len(w) > 1 else 0.0
    z_q = float(norm.ppf(quantile))
    cutoff_w = max(med_w + z_q * mad_w, 0.0)
    return float(np.power(cutoff_w, 1.5))


def extract_ex_stress_sample(df_changes: pd.DataFrame) -> pd.DataFrame:
    """Exclude all trading sessions falling inside configured financial stress windows."""
    stress_windows = split_by_stress_periods(df_changes)
    stress_idx = pd.DatetimeIndex([])
    for df_stress in stress_windows.values():
        stress_idx = stress_idx.union(df_stress.index)
    return df_changes.loc[~df_changes.index.isin(stress_idx)].copy()


def fit_robust_pca(
    df: pd.DataFrame,
    k_subspace: int = 4,
    alpha: float = 0.75,
    n_directions: int = 250,
    n_components: int | None = None,
    name: str = "ROBPCA",
    input_type: str = "changes",
    reference_loadings: pd.DataFrame | None = None,
    random_state: int = 42,
) -> PCAResult:
    """Fit ROBPCA (Hubert, Rousseeuw & Vanden Branden, Technometrics 2005).

    Stage 1 identifies a clean h-subset via Stahel-Donoho outlyingness, extracts an
    initial k-dimensional subspace, and refines the clean set via orthogonal-distance
    reweighting. Stage 2 projects onto the k-dimensional subspace (eliminating NSS
    collinearity) and runs reweighted Fast-MCD in R^k before transforming back to R^p.
    """
    clean_df = df.dropna(how="any").copy()
    if len(clean_df) < 2 or clean_df.shape[1] < 1:
        raise ValueError("ROBPCA requires at least 2 observations and 1 maturity column.")

    tenors = list(clean_df.columns)
    n_obs, n_features = clean_df.shape
    values = clean_df.to_numpy(dtype=float)
    k_sub = min(k_subspace, n_features)

    # Stage 1a: Stahel-Donoho outlyingness -> initial clean subset H0.
    outl = _stahel_donoho_outlyingness(values, n_directions=n_directions, random_state=random_state)
    h_size = min(n_obs, max(k_sub + 2, int(np.ceil(alpha * n_obs))))
    h0_idx = np.argsort(outl)[:h_size]

    mu0 = values[h0_idx].mean(axis=0)
    cov0 = np.cov(values[h0_idx], rowvar=False, ddof=1)
    eigvals0, eigvecs0 = np.linalg.eigh(cov0)
    p0 = eigvecs0[:, np.argsort(eigvals0)[::-1][:k_sub]]

    # Stage 1b: Preliminary orthogonal distances and OD-reweighted subset H1.
    centered0 = values - mu0
    od0 = np.linalg.norm(centered0 - (centered0 @ p0) @ p0.T, axis=1)
    cutoff_od0 = _wilson_hilferty_cutoff(od0[h0_idx], quantile=0.975)
    h1_mask = od0 <= cutoff_od0
    if int(np.sum(h1_mask)) < h_size:
        h1_idx = np.argsort(od0)[:h_size]
    else:
        h1_idx = np.flatnonzero(h1_mask)

    mu1 = values[h1_idx].mean(axis=0)
    cov_h1 = np.cov(values[h1_idx], rowvar=False, ddof=1)
    eigvals1, eigvecs1 = np.linalg.eigh(cov_h1)
    p1 = eigvecs1[:, np.argsort(eigvals1)[::-1][:k_sub]]

    # Stage 2: Fast-MCD inside the k-dimensional subspace R^k (full rank, zero collinearity).
    y_sub = (values - mu1) @ p1
    y_h1 = y_sub[h1_idx]
    if len(y_h1) > k_sub + 2:
        mcd = MinCovDet(support_fraction=alpha, random_state=random_state).fit(y_h1)
        mu_mcd = mcd.location_
        cov_mcd = mcd.covariance_
    else:
        mu_mcd = y_h1.mean(axis=0)
        cov_mcd = np.cov(y_h1, rowvar=False, ddof=1)

    eigvals_k, eigvecs_k = np.linalg.eigh(cov_mcd)
    order_k = np.argsort(eigvals_k)[::-1]
    eigvals_k = np.maximum(eigvals_k[order_k], 0.0)
    l_k = eigvecs_k[:, order_k]

    mu_robpca = mu1 + p1 @ mu_mcd
    v_k = p1 @ l_k

    # Complete exact orthonormal basis V = [V_k, V_perp] and full spectrum in R^p.
    if k_sub < n_features:
        u_full, _, _ = np.linalg.svd(v_k, full_matrices=True)
        q_perp = u_full[:, k_sub:]
        cov_perp = q_perp.T @ cov_h1 @ q_perp
        eigvals_p, eigvecs_p = np.linalg.eigh(cov_perp)
        order_p = np.argsort(eigvals_p)[::-1]
        eigvals_p = np.maximum(eigvals_p[order_p], 0.0)
        v_perp = q_perp @ eigvecs_p[:, order_p]
        eigvals = np.concatenate([eigvals_k, eigvals_p])
        eigvecs = np.hstack([v_k, v_perp])
    else:
        eigvals = eigvals_k
        eigvecs = v_k

    cov_mat = eigvecs @ np.diag(eigvals) @ eigvecs.T
    cov_df = pd.DataFrame(cov_mat, index=tenors, columns=tenors)

    total_var = float(eigvals.sum())
    explained_ratio = eigvals / total_var if total_var > 0.0 else np.zeros_like(eigvals)
    cum_ratio = np.cumsum(explained_ratio)

    pc_names = [f"PC{i + 1}" for i in range(n_features)]
    loadings_df = pd.DataFrame(eigvecs, index=tenors, columns=pc_names)
    scores_df = pd.DataFrame((values - mu_robpca) @ eigvecs, index=clean_df.index, columns=pc_names)

    loadings_df, scores_df = align_loading_signs(
        loadings_df,
        scores_df,
        reference_loadings=reference_loadings,
    )

    k_out = n_features if n_components is None else min(n_components, n_features)
    selected_pcs = pc_names[:k_out]
    mean_series = pd.Series(mu_robpca, index=tenors, dtype=float)
    unit_scale = pd.Series(1.0, index=tenors, dtype=float)

    return PCAResult(
        name=name,
        input_type=input_type,
        matrix_type="robpca",
        tenors=tenors,
        n_obs=n_obs,
        mean=mean_series,
        scale=unit_scale,
        cov_matrix=cov_df,
        eigenvalues=pd.Series(eigvals[:k_out], index=selected_pcs, name="eigenvalue"),
        explained_variance_ratio=pd.Series(
            explained_ratio[:k_out], index=selected_pcs, name="explained_variance_ratio"
        ),
        cumulative_variance_ratio=pd.Series(
            cum_ratio[:k_out], index=selected_pcs, name="cumulative_variance_ratio"
        ),
        loadings=loadings_df[selected_pcs],
        scores=scores_df[selected_pcs],
    )


def compute_robpca_outlier_map(
    df_changes: pd.DataFrame,
    robpca_result: PCAResult,
    k_subspace: int = 3,
    quantile: float = 0.975,
) -> pd.DataFrame:
    """Compute Hubert-Rousseeuw Score Distances (SD), Orthogonal Distances (OD), and quadrants."""
    clean_df = df_changes.dropna(how="any")[robpca_result.tenors]
    values = clean_df.to_numpy(dtype=float)
    mu_vec = robpca_result.mean.loc[robpca_result.tenors].to_numpy(dtype=float)
    v_k = robpca_result.loadings.loc[robpca_result.tenors].iloc[:, :k_subspace].to_numpy(dtype=float)
    lam_k = np.maximum(robpca_result.eigenvalues.iloc[:k_subspace].to_numpy(dtype=float), 1e-12)

    centered = values - mu_vec
    scores_k = centered @ v_k
    recon_k = scores_k @ v_k.T

    sd = np.sqrt(np.sum((scores_k**2) / lam_k[None, :], axis=1))
    od = np.linalg.norm(centered - recon_k, axis=1)

    sd_cutoff = float(np.sqrt(chi2.ppf(quantile, df=k_subspace)))
    od_cutoff = _wilson_hilferty_cutoff(od, quantile=quantile)

    outlier_classes = np.where(
        sd > sd_cutoff,
        np.where(od > od_cutoff, "Bad Leverage", "Good Leverage"),
        np.where(od > od_cutoff, "Orthogonal Outlier", "Regular"),
    )

    # Map dates to configured financial stress windows.
    stress_windows = split_by_stress_periods(clean_df)
    stress_labels = pd.Series("Normal / Other", index=clean_df.index, dtype=object)
    for label, df_stress in stress_windows.items():
        stress_labels.loc[stress_labels.index.isin(df_stress.index)] = label

    out_df = pd.DataFrame(
        {
            "Score_Distance": sd,
            "Orthogonal_Distance": od,
            "SD_Cutoff": sd_cutoff,
            "OD_Cutoff": od_cutoff,
            "Outlier_Class": outlier_classes,
            "Stress_Window": stress_labels.to_numpy(),
        },
        index=clean_df.index,
    )
    out_df.index.name = clean_df.index.name or "date"
    return out_df


def build_classic_vs_robust_summary(
    regimes_changes: dict[str, pd.DataFrame],
    k_subspace: int = 4,
    alpha: float = 0.75,
) -> tuple[dict[str, PCAResult], dict[str, PCAResult], pd.DataFrame]:
    """Fit classical and ROBPCA across regimes plus an Ex-Stress benchmark."""
    classic_model = YieldCurvePCA(scale=False, input_type="changes")
    classic_results = classic_model.fit_regimes(regimes_changes)

    full_key = "Full Sample (2004-Present)"
    if full_key not in regimes_changes:
        full_key = next(iter(regimes_changes))
    ref_loadings = classic_results[full_key].loadings

    ex_stress_key = "Ex-Stress Benchmark"
    ex_stress_df = extract_ex_stress_sample(regimes_changes[full_key])
    datasets: dict[str, pd.DataFrame] = {**regimes_changes, ex_stress_key: ex_stress_df}
    classic_results[ex_stress_key] = fit_pca(
        ex_stress_df,
        scale=False,
        name=ex_stress_key,
        input_type="changes",
        reference_loadings=ref_loadings,
    )

    robust_results: dict[str, PCAResult] = {}
    rows: list[dict[str, object]] = []

    for label, df_reg in datasets.items():
        c_res = classic_results[label]
        r_res = fit_robust_pca(
            df_reg,
            k_subspace=k_subspace,
            alpha=alpha,
            name=f"{label} (ROBPCA)",
            input_type="changes",
            reference_loadings=c_res.loadings,
        )
        robust_results[label] = r_res
        sim = compute_loading_similarity(c_res, r_res, n_components=3)

        rows.append(
            {
                "Regime": label,
                "Classic_PC1_Var(%)": 100.0 * float(c_res.explained_variance_ratio["PC1"]),
                "Robust_PC1_Var(%)": 100.0 * float(r_res.explained_variance_ratio["PC1"]),
                "Classic_Cum3_Var(%)": 100.0 * float(c_res.cumulative_variance_ratio["PC3"]),
                "Robust_Cum3_Var(%)": 100.0 * float(r_res.cumulative_variance_ratio["PC3"]),
                "Classic_Total_Var": float(c_res.eigenvalues.sum()),
                "Robust_Total_Var": float(r_res.eigenvalues.sum()),
                "Cos_PC1": sim["Cos_PC1"],
                "Cos_PC2": sim["Cos_PC2"],
                "Cos_PC3": sim["Cos_PC3"],
                "Krzanowski_S": sim["Krzanowski_S"],
                "Max_Principal_Angle_Deg": sim["Max_Principal_Angle_Deg"],
            }
        )

    summary = pd.DataFrame(rows).set_index("Regime")
    return classic_results, robust_results, summary


def compute_rolling_pca_stability(
    df_changes: pd.DataFrame,
    reference_result: PCAResult,
    window: int = 252,
    step: int = 10,
    k_subspace: int = 4,
    alpha: float = 0.75,
) -> pd.DataFrame:
    """Compare rolling Classical PCA vs. ROBPCA stability against a structural reference."""
    clean = df_changes.dropna(how="any")
    n_obs = len(clean)
    if n_obs < window:
        raise ValueError(f"Rolling window ({window}) exceeds observations ({n_obs}).")

    end_indices = list(range(window, n_obs + 1, step))
    if end_indices[-1] != n_obs:
        end_indices.append(n_obs)

    rows: list[dict[str, object]] = []
    for end_idx in end_indices:
        sub = clean.iloc[end_idx - window : end_idx]
        c_res = fit_pca(
            sub,
            scale=False,
            name=f"Classic_Roll_{end_idx}",
            input_type="changes",
            reference_loadings=reference_result.loadings,
        )
        r_res = fit_robust_pca(
            sub,
            k_subspace=k_subspace,
            alpha=alpha,
            n_directions=120,
            name=f"ROBPCA_Roll_{end_idx}",
            input_type="changes",
            reference_loadings=reference_result.loadings,
        )
        c_sim = compute_loading_similarity(reference_result, c_res, n_components=3)
        r_sim = compute_loading_similarity(reference_result, r_res, n_components=3)

        c_mean_cos3 = float(np.mean([c_sim["Cos_PC1"], c_sim["Cos_PC2"], c_sim["Cos_PC3"]]))
        r_mean_cos3 = float(np.mean([r_sim["Cos_PC1"], r_sim["Cos_PC2"], r_sim["Cos_PC3"]]))

        rows.append(
            {
                "date": clean.index[end_idx - 1],
                "Classic_PC1_Var(%)": 100.0 * float(c_res.explained_variance_ratio["PC1"]),
                "Robust_PC1_Var(%)": 100.0 * float(r_res.explained_variance_ratio["PC1"]),
                "Classic_Cum3_Var(%)": 100.0 * float(c_res.cumulative_variance_ratio["PC3"]),
                "Robust_Cum3_Var(%)": 100.0 * float(r_res.cumulative_variance_ratio["PC3"]),
                "Classic_Cos_PC1": c_sim["Cos_PC1"],
                "Robust_Cos_PC1": r_sim["Cos_PC1"],
                "Classic_Cos_PC2": c_sim["Cos_PC2"],
                "Robust_Cos_PC2": r_sim["Cos_PC2"],
                "Classic_Cos_PC3": c_sim["Cos_PC3"],
                "Robust_Cos_PC3": r_sim["Cos_PC3"],
                "Classic_Krzanowski_S": c_sim["Krzanowski_S"],
                "Robust_Krzanowski_S": r_sim["Krzanowski_S"],
                "Classic_Mean_Cos3": c_mean_cos3,
                "Robust_Mean_Cos3": r_mean_cos3,
            }
        )

    rolling_df = pd.DataFrame(rows).set_index("date")
    rolling_df.index.name = "date"
    return rolling_df


def evaluate_stress_periods_pca(
    df_changes: pd.DataFrame,
    classic_ref: PCAResult,
    robust_ref: PCAResult,
    n_components: int = 3,
    k_subspace: int = 4,
    alpha: float = 0.75,
) -> pd.DataFrame:
    """Compare in-stress Classical PCA vs. ROBPCA stability and variance across crises."""
    stress_windows = split_by_stress_periods(df_changes)
    rows: list[dict[str, object]] = []

    for label, df_stress in stress_windows.items():
        clean_stress = df_stress.dropna(how="any")
        if len(clean_stress) < 5:
            continue

        in_classic = fit_pca(
            clean_stress,
            scale=False,
            name=f"{label} (Classic)",
            input_type="changes",
            reference_loadings=robust_ref.loadings,
        )
        in_robust = fit_robust_pca(
            clean_stress,
            k_subspace=k_subspace,
            alpha=alpha,
            name=f"{label} (ROBPCA)",
            input_type="changes",
            reference_loadings=robust_ref.loadings,
        )

        sim_c = compute_loading_similarity(robust_ref, in_classic, n_components=n_components)
        sim_r = compute_loading_similarity(robust_ref, in_robust, n_components=n_components)

        c_mean_cos3 = float(np.mean([sim_c["Cos_PC1"], sim_c["Cos_PC2"], sim_c["Cos_PC3"]]))
        r_mean_cos3 = float(np.mean([sim_r["Cos_PC1"], sim_r["Cos_PC2"], sim_r["Cos_PC3"]]))

        rows.append(
            {
                "Stress_Period": label,
                "Obs": len(clean_stress),
                "Start_Date": clean_stress.index.min().strftime("%Y-%m-%d"),
                "End_Date": clean_stress.index.max().strftime("%Y-%m-%d"),
                "Total_Var_Classic_(bps2)": float(in_classic.eigenvalues.sum()),
                "Total_Var_Robust_(bps2)": float(in_robust.eigenvalues.sum()),
                "Classic_PC1_Var(%)": 100.0 * float(in_classic.explained_variance_ratio["PC1"]),
                "Robust_PC1_Var(%)": 100.0 * float(in_robust.explained_variance_ratio["PC1"]),
                "Classic_Cum3_Var(%)": 100.0 * float(in_classic.cumulative_variance_ratio[f"PC{n_components}"]),
                "Robust_Cum3_Var(%)": 100.0 * float(in_robust.cumulative_variance_ratio[f"PC{n_components}"]),
                "Classic_Cos_PC1": sim_c["Cos_PC1"],
                "Robust_Cos_PC1": sim_r["Cos_PC1"],
                "Classic_Cos_PC2": sim_c["Cos_PC2"],
                "Robust_Cos_PC2": sim_r["Cos_PC2"],
                "Classic_Cos_PC3": sim_c["Cos_PC3"],
                "Robust_Cos_PC3": sim_r["Cos_PC3"],
                "Classic_Mean_Cos3": c_mean_cos3,
                "Robust_Mean_Cos3": r_mean_cos3,
                "Classic_Krzanowski_S": sim_c["Krzanowski_S"],
                "Robust_Krzanowski_S": sim_r["Krzanowski_S"],
                "Classic_Max_Angle_Deg": sim_c["Max_Principal_Angle_Deg"],
                "Robust_Max_Angle_Deg": sim_r["Max_Principal_Angle_Deg"],
            }
        )

    return pd.DataFrame(rows).set_index("Stress_Period")
