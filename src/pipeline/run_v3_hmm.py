from pathlib import Path
import joblib
import pandas as pd

from src.models.hmm_regimes import fit_hmm_regimes
from src.data.io import load_processed, save_output
from src.features.weekly_builder import build_weekly_features
from src.config.config import OUTPUTS_DIR, MODELS_DIR


WEEKLY_BASE_NAME = "macro_weekly_base"
OUT_WEEKLY_HMM_NAME = "macro_weekly_v3_hmm"
OUT_BIC_NAME = "hmm_v3_bic"
OUT_MODEL_PATH = MODELS_DIR / "hmm_v3.joblib"


def load_or_build_weekly():
    """
    Carga el weekly base si existe.
    Si no existe, ejecuta build_weekly_features() y lo devuelve.
    """
    try:
        weekly = load_processed(WEEKLY_BASE_NAME)
        print(f"[OK] Weekly base cargado desde PROCESSED ({weekly.shape} filas)")
    except FileNotFoundError:
        print("[INFO] No existe macro_weekly_base, construyendo con build_weekly_features()...")
        weekly, features, scaler = build_weekly_features()
        print(f"[OK] Weekly base construido ({weekly.shape} filas)")

    return weekly


def main():
    print("=== RegimeFlow v3 – HMM Regimes ===")

    # 1) Cargar (o construir) weekly base
    weekly = load_or_build_weekly()
    weekly = weekly.sort_index()

    # 2) Definir features para el HMM
    #    (columnas generadas en weekly_builder)
    feature_cols = [
        "sp500_ret_1w",
        "sp500_ret_4w",
        "sp500_rolling_vol_12w",
        "yield_2y",
        "yield_10y",
        "yield_curve_10y_2y",
        "vix",
        "vix_chg_4w",
        "unemployment",
        "unemployment_chg_4w",
        "fed_funds",
        "fed_funds_chg_4w",
    ]

    # Validar que todas existan
    missing = [c for c in feature_cols if c not in weekly.columns]
    if missing:
        raise KeyError(f"Faltan columnas en weekly para HMM: {missing}")

    # 3) Ajustar HMM en grid de nº de estados
    result = fit_hmm_regimes(
        df=weekly,
        feature_cols=feature_cols,
        n_states_grid=[3, 4, 5, 6],
        regime_col="regime_hmm_v3",
        regime_conf_col="regime_hmm_v3_conf",
        covariance_type="diag",   # puedes cambiar a 'full' si todo va estable
        random_state=42,
        n_init=5,
    )

    print(
        f"[OK] Mejor HMM: n_states={result.best_n_states}, "
        f"BIC={result.best_bic:.2f}"
    )

    # 4) Guardar tabla de BICs
    bic_df = result.bic_table
    save_output(bic_df, OUT_BIC_NAME)
    print(f"[OK] BICs guardados en {OUTPUTS_DIR / (OUT_BIC_NAME + '.parquet')}")

    # 5) Guardar weekly con regímenes HMM
    df_hmm = result.df_with_regimes
    save_output(df_hmm, OUT_WEEKLY_HMM_NAME)
    print(f"[OK] Weekly+HMM guardado en {OUTPUTS_DIR / (OUT_WEEKLY_HMM_NAME + '.parquet')}")

    # 6) Guardar modelo + scaler + lista de features
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "hmm": result.model,
            "scaler": result.scaler,
            "features": result.feature_cols,
        },
        OUT_MODEL_PATH,
    )
    print(f"[OK] Modelo HMM v3 guardado en {OUT_MODEL_PATH}")

    print("✅ Pipeline v3 HMM terminado.")


if __name__ == "__main__":
    main()
