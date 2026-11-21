"""High-level PCA model interface for single samples and multi-regime comparisons."""

import pandas as pd

from pca_ytm.pca.decomposition import PCAResult, fit_pca


class YieldCurvePCA:
    """Estimator wrapper for classical PCA on yield curve levels or daily changes."""

    def __init__(
        self,
        n_components: int | None = None,
        scale: bool = False,
        input_type: str = "changes",
    ) -> None:
        self.n_components = n_components
        self.scale = scale
        self.input_type = input_type

    def fit(
        self,
        df: pd.DataFrame,
        name: str = "Sample",
        reference_loadings: pd.DataFrame | None = None,
    ) -> PCAResult:
        """Fit PCA on a single dataset with optional loading-sign reference."""
        return fit_pca(
            df=df,
            n_components=self.n_components,
            scale=self.scale,
            name=name,
            input_type=self.input_type,
            reference_loadings=reference_loadings,
        )

    def fit_regimes(
        self,
        regimes_dict: dict[str, pd.DataFrame],
        reference_key: str = "Full Sample (2004-Present)",
    ) -> dict[str, PCAResult]:
        """Fit PCA across multiple regimes while aligning eigenvector signs consistently."""
        fitted: dict[str, PCAResult] = {}
        ref_loadings: pd.DataFrame | None = None

        if reference_key in regimes_dict:
            ref_result = self.fit(regimes_dict[reference_key], name=reference_key)
            fitted[reference_key] = ref_result
            ref_loadings = ref_result.loadings

        for label, df_reg in regimes_dict.items():
            if label == reference_key:
                continue
            fitted[label] = self.fit(
                df_reg,
                name=label,
                reference_loadings=ref_loadings,
            )

        return {label: fitted[label] for label in regimes_dict}
