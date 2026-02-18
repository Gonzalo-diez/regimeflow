from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Dict, Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from hmmlearn.hmm import GaussianHMM


@dataclass
class HMMRegimeResult:
    df_with_regimes: pd.DataFrame
    model: GaussianHMM
    scaler: StandardScaler
    feature_cols: List[str]
    bic_table: pd.DataFrame
    best_n_states: int
    best_bic: float


def _compute_bic_hmm(
    model: GaussianHMM,
    X: np.ndarray,
) -> float:
    """
    Calcula un BIC aproximado para un GaussianHMM.

    BIC = -2 * logL + k * log(N)
    donde:
      - logL es la log-likelihood del modelo
      - k es el número aproximado de parámetros
      - N es el número de observaciones
    """
    logL = model.score(X)
    n_samples, n_features = X.shape
    n_states = model.n_components

    # Aproximación del nº de parámetros:
    # - medias: n_states * n_features
    # - covarianzas diagonales: n_states * n_features
    # - weights iniciales: (n_states - 1)
    # - matriz de transición: n_states * (n_states - 1)
    n_params = (
        n_states * n_features  # means
        + n_states * n_features  # cov diag
        + (n_states - 1)  # startprob
        + n_states * (n_states - 1)  # transmat
    )

    bic = -2.0 * logL + n_params * np.log(n_samples)
    return bic


def fit_hmm_regimes(
    df: pd.DataFrame,
    feature_cols: List[str],
    n_states_grid: List[int] = None,
    regime_col: str = "regime_hmm_v3",
    regime_conf_col: str = "regime_hmm_v3_conf",
    random_state: int = 42,
    covariance_type: str = "full",
    n_init: int = 5,
    standardize: bool = True,
) -> HMMRegimeResult:
    """
    Ajusta un GaussianHMM sobre variables macro y etiqueta los regímenes.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame con columnas macro (ya sin NaNs).
    feature_cols : list of str
        Features a usar para el HMM.
    n_states_grid : list of int, default None
        Cantidad de estados a testear (ej: [3, 4, 5, 6]).
        Si es None, se usa [3, 4, 5, 6].
    regime_col : str
        Nombre de la columna de régimen asignado.
    regime_conf_col : str
        Nombre de la columna de confianza del régimen (probabilidad máxima).
    random_state : int
        Semilla.
    covariance_type : str
        Tipo de covarianza de GaussianHMM ('full', 'diag', etc.).
    n_init : int
        Nº de inicializaciones por cada n_states.
    standardize : bool
        Si True, aplica StandardScaler a las features.

    Returns
    -------
    HMMRegimeResult
    """

    if n_states_grid is None:
        n_states_grid = [3, 4, 5, 6, 7, 8]

    # Copia de trabajo
    df = df.copy()

    # ------------------------------------------------------------------
    # 1) Construir matriz X
    # ------------------------------------------------------------------
    X = df[feature_cols].values.astype(float)

    scaler = None
    if standardize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    # Índices válidos (por si en el futuro filtramos NaNs, etc.)
    idx = df.index

    # ------------------------------------------------------------------
    # 2) Búsqueda de mejor nº de estados por BIC
    # ------------------------------------------------------------------
    rows_bic: List[Dict[str, Any]] = []
    best_bic = np.inf
    best_model: GaussianHMM | None = None
    best_n = None

    for n_states in n_states_grid:
        for init in range(n_init):
            hmm = GaussianHMM(
                n_components=n_states,
                covariance_type=covariance_type,
                n_iter=500,
                random_state=random_state + init,
                verbose=False,
            )

            try:
                hmm.fit(X)
                bic = _compute_bic_hmm(hmm, X)
            except Exception:
                # Si algo explota en esta combinación, seguimos
                continue

            rows_bic.append(
                {
                    "n_states": n_states,
                    "init": init,
                    "bic": bic,
                }
            )

            if bic < best_bic:
                best_bic = bic
                best_model = hmm
                best_n = n_states

    if best_model is None:
        raise RuntimeError("No se pudo ajustar ningún HMM válido en la grid dada.")

    bic_df = pd.DataFrame(rows_bic).sort_values("bic").reset_index(drop=True)

    # ------------------------------------------------------------------
    # 3) Asignar regímenes + confianza
    # ------------------------------------------------------------------
    # predict -> secuencia de estados más probable (Viterbi)
    regimes = best_model.predict(X)

    # predict_proba -> posterior gamma_t(i): prob estado i dado la obs t
    # Tomamos la probabilidad máxima como "confianza"
    posteriors = best_model.predict_proba(X)
    max_probs = posteriors.max(axis=1)

    df_out = df.copy()
    df_out.loc[idx, regime_col] = regimes
    df_out.loc[idx, regime_conf_col] = max_probs
    df_out[regime_col] = df_out[regime_col].astype("Int64")

    return HMMRegimeResult(
        df_with_regimes=df_out,
        model=best_model,
        scaler=scaler,
        feature_cols=feature_cols,
        bic_table=bic_df,
        best_n_states=best_n,
        best_bic=best_bic,
    )
