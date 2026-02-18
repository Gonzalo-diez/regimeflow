from pathlib import Path
import joblib

import pandas as pd

from src.data.downloader import build_raw_dataset
from src.data.io import save_output
from src.features.weekly_builder_v4 import build_weekly_v4
from src.models.hmm_regimes import fit_hmm_regimes
from src.config.config import RAW_DIR, OUTPUTS_DIR, MODELS_DIR


OUT_DUAL_WEEKLY_NAME = "macro_weekly_v4_hmm_dual"
OUT_MACRO_BIC_NAME = "hmm_v4_macro_bic"
OUT_MARKET_BIC_NAME = "hmm_v4_market_bic"

OUT_MACRO_MODEL_PATH = MODELS_DIR / "hmm_v4_macro.joblib"
OUT_MARKET_MODEL_PATH = MODELS_DIR / "hmm_v4_market.joblib"


def _split_macro_market_features(df_weekly: pd.DataFrame):
    """
    Separa features en:
    - macro_features: tasas, liquidez, inflación, desempleo, etc.
    - market_features: sp500, vix, dxy, spreads de crédito, realized vol, etc.
    """
    # Tomamos todas las columnas menos el nivel de sp500
    all_features = [c for c in df_weekly.columns if c != "sp500"]

    market_cols = []
    for col in all_features:
        # Bloque “mercado”: precios, volatilidad, dólar, spreads de crédito
        if (
            col.startswith("sp500")
            or col.startswith("vix")
            or col.startswith("dxy")
            or "realized_vol" in col
            or "hy_oas" in col
            or "ig_oas" in col
        ):
            market_cols.append(col)

    macro_cols = [c for c in all_features if c not in market_cols]

    if not macro_cols:
        raise ValueError("No se detectaron columnas macro para el HMM macro.")
    if not market_cols:
        raise ValueError("No se detectaron columnas de mercado para el HMM de mercado.")

    return macro_cols, market_cols


def main():
    print("=== RegimeFlow v4 - Entrenamiento HMM Dual (Macro + Mercado) ===")

    # ------------------------------------------------------------------
    # 1) Dataset crudo actualizado (S&P + macro de FRED)
    # ------------------------------------------------------------------
    print("[INFO] Descargando/actualizando dataset diario base (S&P + macro)...")
    build_raw_dataset()

    # ------------------------------------------------------------------
    # 2) Dataset semanal v4 con todas las features
    # ------------------------------------------------------------------
    print("[INFO] Construyendo dataset semanal v4...")
    weekly, _, _ = build_weekly_v4()
    print(f"[OK] Dataset semanal v4 con shape: {weekly.shape}")

    # ------------------------------------------------------------------
    # 3) Separar features macro vs mercado
    # ------------------------------------------------------------------
    macro_features, market_features = _split_macro_market_features(weekly)
    print(f"[INFO] Features macro:   {len(macro_features)} columnas")
    print(f"[INFO] Features mercado: {len(market_features)} columnas")

    # ------------------------------------------------------------------
    # 4) Entrenar HMM Macro
    # ------------------------------------------------------------------
    print("\n[INFO] Entrenando HMM Macro (ciclo económico)...")
    macro_result = fit_hmm_regimes(
        df=weekly,
        feature_cols=macro_features,
        n_states_grid=[3, 4, 5],
        regime_col="regime_macro_v4",
        regime_conf_col="regime_macro_v4_conf",
        random_state=42,
        covariance_type="diag",
        n_init=20,
        standardize=True,
    )
    print("[OK] HMM Macro entrenado.")
    print(f"[INFO] Mejor número de estados (macro): {macro_result.best_n_states}")
    print(f"[INFO] Mejor BIC (macro): {macro_result.best_bic:.2f}")

    # ------------------------------------------------------------------
    # 5) Entrenar HMM Mercado
    # ------------------------------------------------------------------
    print("\n[INFO] Entrenando HMM Mercado (ciclo de riesgo de mercado)...")
    market_result = fit_hmm_regimes(
        df=weekly,
        feature_cols=market_features,
        n_states_grid=[3, 4, 5],
        regime_col="regime_mkt_v4",
        regime_conf_col="regime_mkt_v4_conf",
        random_state=42,
        covariance_type="diag",
        n_init=20,
        standardize=True,
    )
    print("[OK] HMM Mercado entrenado.")
    print(f"[INFO] Mejor número de estados (mercado): {market_result.best_n_states}")
    print(f"[INFO] Mejor BIC (mercado): {market_result.best_bic:.2f}")

    # ------------------------------------------------------------------
    # 6) Unir regímenes macro + mercado y guardar output semanal
    # ------------------------------------------------------------------
    df_macro = macro_result.df_with_regimes.copy()
    df_market = market_result.df_with_regimes[["regime_mkt_v4", "regime_mkt_v4_conf"]]

    df_merged = df_macro.join(df_market, how="left")
    out_path = save_output(df_merged, OUT_DUAL_WEEKLY_NAME)
    print(f"[OK] Dataset semanal con regímenes macro + mercado guardado en {out_path}")

    # ------------------------------------------------------------------
    # 7) Guardar tablas de BIC
    # ------------------------------------------------------------------
    macro_bic_path = save_output(macro_result.bic_table, OUT_MACRO_BIC_NAME)
    market_bic_path = save_output(market_result.bic_table, OUT_MARKET_BIC_NAME)
    print(f"[OK] Tabla BIC Macro guardada en {macro_bic_path}")
    print(f"[OK] Tabla BIC Mercado guardada en {market_bic_path}")

    # ------------------------------------------------------------------
    # 8) Guardar modelos (HMM + scaler + features)
    # ------------------------------------------------------------------
    joblib.dump(
        {
            "hmm": macro_result.model,
            "scaler": macro_result.scaler,
            "features": macro_result.feature_cols,
        },
        OUT_MACRO_MODEL_PATH,
    )
    print(f"[OK] Modelo HMM Macro guardado en {OUT_MACRO_MODEL_PATH}")

    joblib.dump(
        {
            "hmm": market_result.model,
            "scaler": market_result.scaler,
            "features": market_result.feature_cols,
        },
        OUT_MARKET_MODEL_PATH,
    )
    print(f"[OK] Modelo HMM Mercado guardado en {OUT_MARKET_MODEL_PATH}")

    print("\n✅ Entrenamiento HMM Dual v4 terminado.")


if __name__ == "__main__":
    main()