from pathlib import Path
import joblib

from src.data.downloader import build_raw_dataset
from src.data.io import save_output
from src.features.weekly_builder_v4 import build_weekly_v4
from src.models.hmm_regimes import fit_hmm_regimes
from src.config.config import RAW_DIR, OUTPUTS_DIR, MODELS_DIR


OUT_WEEKLY_HMM_NAME = "macro_weekly_v4_hmm"
OUT_BIC_NAME = "hmm_v4_bic"
OUT_MODEL_PATH = MODELS_DIR / "hmm_v4.joblib"


def main():
	print("=== RegimeFlow v4 - Pipeline HMM ===")

	# 1) Dataset diario base
	build_raw_dataset()
	raw_path = RAW_DIR / "macro_with_sp500_daily.parquet"
	print(f"[OK] Usando dataset diario existente en {raw_path}")

	# 2) Weekly + features v4
	weekly, features, scaler = build_weekly_v4()

	feature_cols = list(features.columns)
	print(f"[INFO] Entrenando HMM v4 con {len(feature_cols)} features y {len(weekly)} semanas...")

	# 3) Ajustar HMM (mismo helper que v3, cambiando nombres de columnas)
	result = fit_hmm_regimes(
		df=weekly,
		feature_cols=feature_cols,
		regime_col="regime_hmm_v4",
		regime_conf_col="regime_hmm_v4_conf",
	)

	# 4) Guardar dataset con regímenes
	path_weekly_hmm = save_output(result.df_with_regimes, OUT_WEEKLY_HMM_NAME)
	print(f"[OK] Dataset semanal con regímenes v4 guardado en {path_weekly_hmm}")

	# 5) Guardar tabla BIC
	bic_df = result.bic_table
	path_bic = OUTPUTS_DIR / f"{OUT_BIC_NAME}.parquet"
	bic_df.to_parquet(path_bic)
	print(f"[OK] Tabla BIC v4 guardada en {path_bic}")

	# 6) Guardar modelo
	joblib.dump(
		{
			"hmm": result.model,
			"scaler": result.scaler,
			"features": result.feature_cols,
		},
		OUT_MODEL_PATH,
	)
	print(f"[OK] Modelo HMM v4 guardado en {OUT_MODEL_PATH}")

	print("✅ Pipeline v4 HMM terminado.")


if __name__ == "__main__":
	main()