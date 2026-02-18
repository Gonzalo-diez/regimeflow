from pathlib import Path
import joblib
import pandas as pd

from src.models.gaussian_regimes import fit_gaussian_regimes
from src.data.io import load_processed, save_output  # helpers IO v2
from src.features.weekly_builder import build_weekly_features
from src.config.config import OUTPUTS_DIR, MODELS_DIR  # paths globales :contentReference[oaicite:4]{index=4}


WEEKLY_BASE_NAME = "macro_weekly_base"
OUT_WEEKLY_GMM_NAME = "macro_weekly_v2_gaussian"
OUT_BIC_NAME = "gmm_v2_bic"
OUT_MODEL_PATH = MODELS_DIR / "gmm_v2.joblib"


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
    print("=== RegimeFlow v2 – Gaussian Regimes ===")

    # 1) Cargar (o construir) weekly base
    weekly = load_or_build_weekly()

    # 2) Definir features para el GMM (ajusta a lo que tengas realmente en weekly)
    feature_cols = [
        "sp500_ret_1w",
        "sp500_ret_4w",
        "sp500_rolling_vol_12w",
        "fed_funds",
        "balance_sheet",
        "m2",
        "rrp",
        "yield_2y",
        "yield_10y",
        "yield_curve_10y_2y",
        "unemployment",
        "vix",
    ]

    # 3) Ajustar GMM usando el módulo models
    result = fit_gaussian_regimes(
        df=weekly,
        feature_cols=feature_cols,
        n_components_range=range(2, 7),
        random_state=42,
        regime_col="regime_gmm_v2",
        regime_conf_col="regime_gmm_v2_conf",
    )

    print(
        f"[OK] Mejor GMM: n_components={result.best_n_components}, "
        f"BIC={result.best_bic:.2f}"
    )

    # 4) Guardar BICs como output
    result.bic_table.index.name = "n_components"
    save_output(result.bic_table, OUT_BIC_NAME)
    print(f"[OK] BICs guardados en {OUTPUTS_DIR / (OUT_BIC_NAME + '.parquet')}")

    # 5) Guardar weekly con regímenes GMM como output
    save_output(result.df_with_regimes, OUT_WEEKLY_GMM_NAME)
    print(f"[OK] Weekly+GMM guardado en {OUTPUTS_DIR / (OUT_WEEKLY_GMM_NAME + '.parquet')}")

    # 6) Guardar modelo + scaler + lista de features
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "gmm": result.model,
            "scaler": result.scaler,
            "features": result.feature_cols,
        },
        OUT_MODEL_PATH,
    )
    print(f"[OK] Modelo GMM v2 guardado en {OUT_MODEL_PATH}")

    print("✅ Pipeline v2 Gaussian terminado.")


if __name__ == "__main__":
    main()