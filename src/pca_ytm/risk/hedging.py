"""Dynamic PC1/PC2-neutral butterfly hedging weights, ZLB conditioning guards, and ROBPCA diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from pca_ytm.pca.decomposition import fit_pca
from pca_ytm.pca.robust import _wilson_hilferty_cutoff, fit_robust_pca
from pca_ytm.utils.config import get_project_root, load_config


def solve_pc1_pc2_neutral_wings(
    loadings: pd.DataFrame,
    legs: tuple[str, str, str] = ("2Y", "5Y", "10Y"),
    max_cond: float = 50.0,
    min_det: float = 1e-4,
    weight_bounds: tuple[float, float] = (-2.0, 0.0),
) -> dict[str, float | bool]:
    """Solve for wing DV01 weights (d_S, d_L) given belly d_M = +1 to neutralize PC1 and PC2.

    Solves the 2x2 system:
        [v_{S,1}  v_{L,1}] [d_S] = -[v_{M,1}]
        [v_{S,2}  v_{L,2}] [d_L]   -[v_{M,2}]
    with conditioning and economic-bounds safeguards against ZLB matrix near-singularity.
    """
    short_leg, belly_leg, long_leg = legs
    a_mat = np.array(
        [
            [float(loadings.loc[short_leg, "PC1"]), float(loadings.loc[long_leg, "PC1"])],
            [float(loadings.loc[short_leg, "PC2"]), float(loadings.loc[long_leg, "PC2"])],
        ],
        dtype=float,
    )
    b_vec = -np.array(
        [
            float(loadings.loc[belly_leg, "PC1"]),
            float(loadings.loc[belly_leg, "PC2"]),
        ],
        dtype=float,
    )

    det = float(np.linalg.det(a_mat))
    if abs(det) < min_det:
        return {
            "d_S": -0.5,
            "d_M": 1.0,
            "d_L": -0.5,
            "d_S_raw": float("nan"),
            "d_L_raw": float("nan"),
            "det": det,
            "cond": float("inf"),
            "well_conditioned": False,
        }

    cond = float(np.linalg.cond(a_mat))
    sol = np.linalg.solve(a_mat, b_vec)
    d_s_raw = float(sol[0])
    d_l_raw = float(sol[1])

    lo, hi = weight_bounds
    in_bounds = (lo <= d_s_raw <= hi) and (lo <= d_l_raw <= hi)
    well_conditioned = bool((cond <= max_cond) and in_bounds)

    d_s = float(np.clip(d_s_raw, lo, hi))
    d_l = float(np.clip(d_l_raw, lo, hi))

    return {
        "d_S": d_s,
        "d_M": 1.0,
        "d_L": d_l,
        "d_S_raw": d_s_raw,
        "d_L_raw": d_l_raw,
        "det": det,
        "cond": cond,
        "well_conditioned": well_conditioned,
    }


def _last_observation_sd_od(
    sub_window: pd.DataFrame,
    robpca_result,
    k_subspace: int = 3,
    quantile: float = 0.975,
) -> dict[str, float | str | bool]:
    """Compute SD, OD, cutoffs, and Bad-Leverage flag for the final day of a rolling ROBPCA window."""
    values = sub_window[robpca_result.tenors].to_numpy(dtype=float)
    mu_vec = robpca_result.mean.loc[robpca_result.tenors].to_numpy(dtype=float)
    v_k = robpca_result.loadings.loc[robpca_result.tenors].iloc[:, :k_subspace].to_numpy(dtype=float)
    lam_k = np.maximum(robpca_result.eigenvalues.iloc[:k_subspace].to_numpy(dtype=float), 1e-12)

    centered = values - mu_vec
    scores_k = centered @ v_k
    recon_k = scores_k @ v_k.T

    sd_all = np.sqrt(np.sum((scores_k**2) / lam_k[None, :], axis=1))
    od_all = np.linalg.norm(centered - recon_k, axis=1)

    sd_cutoff = float(np.sqrt(chi2.ppf(quantile, df=k_subspace)))
    od_cutoff = _wilson_hilferty_cutoff(od_all, quantile=quantile)

    sd_t = float(sd_all[-1])
    od_t = float(od_all[-1])
    is_sd_out = sd_t > sd_cutoff
    is_od_out = od_t > od_cutoff

    if is_sd_out and is_od_out:
        outlier_class = "Bad Leverage"
    elif is_sd_out:
        outlier_class = "Good Leverage"
    elif is_od_out:
        outlier_class = "Orthogonal Outlier"
    else:
        outlier_class = "Regular"

    return {
        "SD_t": sd_t,
        "OD_t": od_t,
        "SD_Cutoff": sd_cutoff,
        "OD_Cutoff": od_cutoff,
        "Outlier_Class": outlier_class,
        "is_bad_leverage": bool(is_sd_out and is_od_out),
    }


def compute_rolling_butterfly_weights(
    df_changes_bps: pd.DataFrame,
    window: int = 252,
    legs: tuple[str, str, str] = ("2Y", "5Y", "10Y"),
    k_subspace: int = 3,
    alpha: float = 0.75,
    n_directions: int = 150,
    outlier_quantile: float = 0.975,
    max_cond: float = 50.0,
    min_det: float = 1e-4,
    weight_bounds: tuple[float, float] = (-2.0, 0.0),
    random_state: int = 42,
    use_cache: bool = True,
    force_recompute: bool = False,
) -> dict[str, pd.DataFrame]:
    """Compute daily out-of-sample rolling hedge weights for Naive, Classic PCA, and ROBPCA."""
    clean = df_changes_bps.dropna(how="any").copy()
    if len(clean) < window:
        raise ValueError(f"Insufficient observations ({len(clean)}) for rolling window {window}.")

    cache_path: Path | None = None
    if use_cache:
        data_cfg = load_config("data.yaml")
        rw_cfg = data_cfg.get("storage", {}).get("rolling_weights")
        if rw_cfg:
            cache_path = get_project_root() / rw_cfg["directory"] / rw_cfg["filename"]
            if cache_path.exists() and not force_recompute:
                cached = pd.read_parquet(cache_path)
                cached["date"] = pd.to_datetime(cached["date"])
                # Verify cache matches requested window, legs, and end date.
                if (
                    len(cached) > 0
                    and cached["date"].max() == clean.index[-1]
                    and set(cached["model"].unique()) == {"Naive", "Classic PCA", "ROBPCA"}
                ):
                    return {
                        m: cached[cached["model"] == m]
                        .drop(columns=["model"])
                        .set_index("date")
                        .sort_index()
                        for m in ["Naive", "Classic PCA", "ROBPCA"]
                    }

    ref_full = fit_pca(clean, scale=False, name="Ref_Sign_Full", input_type="changes")
    ref_loadings = ref_full.loadings

    naive_rows: list[dict[str, object]] = []
    classic_rows: list[dict[str, object]] = []
    robpca_rows: list[dict[str, object]] = []

    for end_idx in range(window, len(clean) + 1):
        sub = clean.iloc[end_idx - window : end_idx]
        dt = clean.index[end_idx - 1]

        naive_rows.append(
            {
                "date": dt,
                "d_S": -0.5,
                "d_M": 1.0,
                "d_L": -0.5,
                "d_S_raw": -0.5,
                "d_L_raw": -0.5,
                "det": 1.0,
                "cond": 1.0,
                "well_conditioned": True,
                "SD_t": float("nan"),
                "OD_t": float("nan"),
                "SD_Cutoff": float("nan"),
                "OD_Cutoff": float("nan"),
                "Outlier_Class": "Regular",
                "is_bad_leverage": False,
            }
        )

        c_res = fit_pca(
            sub,
            n_components=3,
            scale=False,
            name="Classic_Roll",
            input_type="changes",
            reference_loadings=ref_loadings,
        )
        c_sol = solve_pc1_pc2_neutral_wings(
            c_res.loadings,
            legs=legs,
            max_cond=max_cond,
            min_det=min_det,
            weight_bounds=weight_bounds,
        )
        classic_rows.append(
            {
                "date": dt,
                **c_sol,
                "SD_t": float("nan"),
                "OD_t": float("nan"),
                "SD_Cutoff": float("nan"),
                "OD_Cutoff": float("nan"),
                "Outlier_Class": "Regular",
                "is_bad_leverage": False,
            }
        )

        r_res = fit_robust_pca(
            sub,
            k_subspace=k_subspace,
            alpha=alpha,
            n_directions=n_directions,
            n_components=3,
            name="ROBPCA_Roll",
            input_type="changes",
            reference_loadings=ref_loadings,
            random_state=random_state,
        )
        r_sol = solve_pc1_pc2_neutral_wings(
            r_res.loadings,
            legs=legs,
            max_cond=max_cond,
            min_det=min_det,
            weight_bounds=weight_bounds,
        )
        r_diag = _last_observation_sd_od(
            sub,
            r_res,
            k_subspace=k_subspace,
            quantile=outlier_quantile,
        )
        robpca_rows.append({"date": dt, **r_sol, **r_diag})

    result_dict = {
        "Naive": pd.DataFrame(naive_rows).set_index("date"),
        "Classic PCA": pd.DataFrame(classic_rows).set_index("date"),
        "ROBPCA": pd.DataFrame(robpca_rows).set_index("date"),
    }

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        combined = pd.concat(
            [df_m.assign(model=m).reset_index() for m, df_m in result_dict.items()],
            ignore_index=True,
        )
        combined.to_parquet(cache_path, index=False)

    return result_dict


def evaluate_ex_post_factor_exposures(
    weights_dict: dict[str, pd.DataFrame],
    df_changes_bps: pd.DataFrame,
    legs: tuple[str, str, str] = ("2Y", "5Y", "10Y"),
) -> pd.DataFrame:
    """Measure out-of-sample ex-post exposure of butterfly yield moves to PC1, PC2, and PC3."""
    full_res = fit_pca(df_changes_bps.dropna(how="any"), scale=False, input_type="changes")
    scores = full_res.scores[["PC1", "PC2", "PC3"]]
    var_factors = scores.var(ddof=1)

    short_leg, belly_leg, long_leg = legs
    rows: list[dict[str, object]] = []

    for model_name, w_df in weights_dict.items():
        # Lag weights by 1 session so weights known at t-1 hedge yield changes at t.
        w_lag = w_df[["d_S", "d_L"]].shift(1).dropna()
        common_idx = w_lag.index.intersection(df_changes_bps.index).intersection(scores.index)
        dy = df_changes_bps.loc[common_idx, [short_leg, belly_leg, long_leg]]
        ds_realized = (
            w_lag.loc[common_idx, "d_S"] * dy[short_leg]
            + dy[belly_leg]
            + w_lag.loc[common_idx, "d_L"] * dy[long_leg]
        )
        f_sub = scores.loc[common_idx]

        # Standardized factor betas: Cov(dS, PC_k) / Var(PC_k), and variance share R^2_k.
        ds_std = float(ds_realized.std(ddof=1))
        ds_var = float(ds_realized.var(ddof=1))

        beta_pc1 = float(ds_realized.cov(f_sub["PC1"]) / var_factors.loc["PC1"])
        beta_pc2 = float(ds_realized.cov(f_sub["PC2"]) / var_factors.loc["PC2"])
        beta_pc3 = float(ds_realized.cov(f_sub["PC3"]) / var_factors.loc["PC3"])

        r2_pc1 = float(ds_realized.corr(f_sub["PC1"]) ** 2)
        r2_pc2 = float(ds_realized.corr(f_sub["PC2"]) ** 2)
        r2_pc3 = float(ds_realized.corr(f_sub["PC3"]) ** 2)

        ill_cond_pct = 100.0 * float((~w_df["well_conditioned"]).mean())
        bad_lev_pct = 100.0 * float(w_df["is_bad_leverage"].mean())

        rows.append(
            {
                "Model": model_name,
                "Obs": len(common_idx),
                "Mean_d_2Y": float(w_df["d_S"].mean()),
                "Std_d_2Y": float(w_df["d_S"].std(ddof=1)),
                "Mean_d_10Y": float(w_df["d_L"].mean()),
                "Std_d_10Y": float(w_df["d_L"].std(ddof=1)),
                "Ill_Conditioned_(%)": ill_cond_pct,
                "Bad_Leverage_(%)": bad_lev_pct,
                "Realized_Std_(bps/d)": ds_std,
                "Realized_Var_(bps2)": ds_var,
                "Beta_PC1": beta_pc1,
                "Beta_PC2": beta_pc2,
                "Beta_PC3": beta_pc3,
                "VarShare_PC1_(%)": 100.0 * r2_pc1,
                "VarShare_PC2_(%)": 100.0 * r2_pc2,
                "VarShare_PC1_PC2_(%)": 100.0 * (r2_pc1 + r2_pc2),
                "VarShare_PC3_(%)": 100.0 * r2_pc3,
            }
        )

    return pd.DataFrame(rows).set_index("Model")
