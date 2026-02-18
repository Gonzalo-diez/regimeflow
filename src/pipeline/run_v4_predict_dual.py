from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd

from src.data.downloader import build_raw_dataset
from src.features.weekly_builder_v4 import build_weekly_v4
from src.data.io import save_output
from src.config.config import MODELS_DIR, OUTPUTS_DIR


MACRO_MODEL_PATH = MODELS_DIR / "hmm_v4_macro.joblib"
MARKET_MODEL_PATH = MODELS_DIR / "hmm_v4_market.joblib"

OUT_PRED_NAME = "v4_dual_hmm_predictions"


def _load_model(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el modelo en {path}")
    return joblib.load(path)


def _infer_posterior_for_series(
    df_weekly: pd.DataFrame,
    model_dict: Dict,
) -> Dict[str, np.ndarray]:
    """
    Calcula:
    - estados más probables
    - probabilidades posteriores (gamma_t) para toda la serie
    Devuelve también los índices válidos (sin NaNs).
    """
    hmm = model_dict["hmm"]
    scaler = model_dict["scaler"]
    feature_cols = model_dict["features"]

    X = df_weekly[feature_cols].dropna()
    if X.empty:
        raise ValueError("No hay observaciones válidas para las features del modelo.")

    X_scaled = scaler.transform(X.values)
    logprob, posteriors = hmm.score_samples(X_scaled)

    states = posteriors.argmax(axis=1)
    conf = posteriors.max(axis=1)

    return {
        "index": X.index,
        "states": states,
        "conf": conf,
        "posteriors": posteriors,
    }


def _forecast_regime_probs(
    hmm,
    current_posterior: np.ndarray,
    horizons: List[int],
) -> Dict[int, np.ndarray]:
    """
    Forecast de probabilidades de régimen a distintos horizontes (en pasos).
    current_posterior: vector de tamaño [n_states] con gamma_T.
    """
    A = hmm.transmat_
    results: Dict[int, np.ndarray] = {}

    for h in horizons:
        if h < 0:
            raise ValueError("El horizonte debe ser >= 0")
        if h == 0:
            results[h] = current_posterior
        else:
            A_h = np.linalg.matrix_power(A, h)
            results[h] = current_posterior @ A_h

    return results


def main():
    print("=== RegimeFlow v4 - Predicción con HMM Dual (Macro + Mercado) ===")

    # ------------------------------------------------------------------
    # 1) Asegurar datos crudos actualizados y reconstruir weekly v4
    # ------------------------------------------------------------------
    print("[INFO] Actualizando dataset diario base (S&P + macro)...")
    build_raw_dataset()

    print("[INFO] Construyendo dataset semanal v4 (última versión)...")
    weekly, _, _ = build_weekly_v4()
    print(f"[OK] Dataset semanal v4 con shape: {weekly.shape}")

    # ------------------------------------------------------------------
    # 2) Cargar modelos HMM Macro y Mercado
    # ------------------------------------------------------------------
    print(f"[INFO] Cargando modelo HMM Macro desde {MACRO_MODEL_PATH}...")
    macro_model = _load_model(MACRO_MODEL_PATH)

    print(f"[INFO] Cargando modelo HMM Mercado desde {MARKET_MODEL_PATH}...")
    market_model = _load_model(MARKET_MODEL_PATH)

    # ------------------------------------------------------------------
    # 3) Inferir regímenes históricos y posterior actual
    # ------------------------------------------------------------------
    print("\n[INFO] Inferiendo regímenes Macro...")
    macro_post = _infer_posterior_for_series(weekly, macro_model)

    print("[INFO] Inferiendo regímenes Mercado...")
    market_post = _infer_posterior_for_series(weekly, market_model)

    # ------------------------------------------------------------------
    # 4) Incorporar columnas de régimen al DF semanal
    # ------------------------------------------------------------------
    df_pred = weekly.copy()

    df_pred["regime_macro_v4"] = pd.NA
    df_pred["regime_macro_v4_conf"] = np.nan
    df_pred.loc[macro_post["index"], "regime_macro_v4"] = macro_post["states"]
    df_pred.loc[macro_post["index"], "regime_macro_v4_conf"] = macro_post["conf"]
    df_pred["regime_macro_v4"] = df_pred["regime_macro_v4"].astype("Int64")

    df_pred["regime_mkt_v4"] = pd.NA
    df_pred["regime_mkt_v4_conf"] = np.nan
    df_pred.loc[market_post["index"], "regime_mkt_v4"] = market_post["states"]
    df_pred.loc[market_post["index"], "regime_mkt_v4_conf"] = market_post["conf"]
    df_pred["regime_mkt_v4"] = df_pred["regime_mkt_v4"].astype("Int64")

    # ------------------------------------------------------------------
    # 5) Extraer la última observación válida (estado actual)
    # ------------------------------------------------------------------
    last_idx = df_pred.dropna(subset=["regime_macro_v4", "regime_mkt_v4"]).index.max()
    if pd.isna(last_idx):
        raise RuntimeError("No se encontró una observación válida con ambos regímenes.")

    print(f"\n[INFO] Última semana con regímenes válidos: {last_idx.date()}")

    macro_gamma_T = macro_post["posteriors"][-1]
    market_gamma_T = market_post["posteriors"][-1]

    macro_state_now = int(df_pred.loc[last_idx, "regime_macro_v4"])
    market_state_now = int(df_pred.loc[last_idx, "regime_mkt_v4"])

    print(f"[RESULT] Régimen Macro actual (índice de estado):   {macro_state_now}")
    print(f"[RESULT] Régimen Mercado actual (índice de estado): {market_state_now}")

    # ------------------------------------------------------------------
    # 6) Forecast de probabilidades de régimen a distintos horizontes
    #     *Horizontes en pasos semanales: 4 ~ 1 mes, 12 ~ 3 meses, 26 ~ 6 meses
    # ------------------------------------------------------------------
    horizons = [0, 4, 12, 26]  # semanas
    macro_forecast = _forecast_regime_probs(
        hmm=macro_model["hmm"],
        current_posterior=macro_gamma_T,
        horizons=horizons,
    )
    market_forecast = _forecast_regime_probs(
        hmm=market_model["hmm"],
        current_posterior=market_gamma_T,
        horizons=horizons,
    )

    # Estructura simple para guardar forecasts
    forecast_rows = []
    for h in horizons:
        row_macro = {
            "horizon_weeks": h,
            "type": "macro",
            **{f"p_state_{i}": p for i, p in enumerate(macro_forecast[h])},
        }
        row_mkt = {
            "horizon_weeks": h,
            "type": "market",
            **{f"p_state_{i}": p for i, p in enumerate(market_forecast[h])},
        }
        forecast_rows.append(row_macro)
        forecast_rows.append(row_mkt)

    df_forecast = pd.DataFrame(forecast_rows)

    # ------------------------------------------------------------------
    # 7) Guardar resultados
    # ------------------------------------------------------------------
    out_path = OUTPUTS_DIR / f"{OUT_PRED_NAME}.parquet"
    df_pred.to_parquet(out_path)
    print(f"\n[OK] Dataset semanal con regímenes actuales guardado en {out_path}")

    out_forecast_path = OUTPUTS_DIR / f"{OUT_PRED_NAME}_forecast.parquet"
    df_forecast.to_parquet(out_forecast_path)
    print(f"[OK] Forecast de probabilidades de régimen guardado en {out_forecast_path}")

    print("\n✅ Predicción con HMM Dual v4 terminada.")


if __name__ == "__main__":
    main()