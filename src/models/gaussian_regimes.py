from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Dict, Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture


@dataclass
class GaussianRegimeResult:
    df_with_regimes: pd.DataFrame
    model: GaussianMixture
    scaler: StandardScaler
    feature_cols: List[str]
    bic_table: pd.DataFrame
    best_n_components: int
    best_bic: float


def fit_gaussian_regimes(
    df: pd.DataFrame,
    feature_cols: List[str],
    n_components_range: range = range(2, 7),
    random_state: int = 42,
    regime_col: str = "regime_gmm_v2",
    regime_conf_col: str = "regime_gmm_v2_conf",
) -> GaussianRegimeResult:
    """
    Ajusta un GaussianMixture sobre df[feature_cols], selecciona n_components por BIC
    y devuelve un nuevo DataFrame con columnas de régimen + confianza, junto con el modelo.

    Parameters
    ----------
    df : DataFrame con las features (index = fechas semanales)
    feature_cols : columnas numéricas a usar en el GMM
    n_components_range : rango de nº de componentes a evaluar (por BIC)
    random_state : semilla
    regime_col : nombre de la columna de régimen a crear
    regime_conf_col : nombre de la columna de confianza (prob max)

    Returns
    -------
    GaussianRegimeResult
    """

    # Validar columnas
    for col in feature_cols:
        if col not in df.columns:
            raise KeyError(f"Falta columna '{col}' en df para el GMM")

    # Drop NaNs solo para el fit
    X = df[feature_cols].copy().dropna()
    idx = X.index

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    bic_scores = []
    best_gmm = None
    best_bic = np.inf
    best_n = None

    for n in n_components_range:
        gmm = GaussianMixture(
            n_components=n,
            covariance_type="full",
            random_state=random_state,
        )
        gmm.fit(X_scaled)
        bic = gmm.bic(X_scaled)
        bic_scores.append({"n_components": n, "bic": bic})

        if bic < best_bic:
            best_bic = bic
            best_gmm = gmm
            best_n = n

    bic_df = pd.DataFrame(bic_scores).set_index("n_components")

    # Asignar regímenes y confianza
    regimes = best_gmm.predict(X_scaled)
    probs = best_gmm.predict_proba(X_scaled)
    max_probs = probs.max(axis=1)

    df_out = df.copy()
    df_out.loc[idx, regime_col] = regimes
    df_out.loc[idx, regime_conf_col] = max_probs

    df_out[regime_col] = df_out[regime_col].astype("Int64")

    return GaussianRegimeResult(
        df_with_regimes=df_out,
        model=best_gmm,
        scaler=scaler,
        feature_cols=feature_cols,
        bic_table=bic_df,
        best_n_components=best_n,
        best_bic=best_bic,
    )