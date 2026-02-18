# src/models/kmeans_regimes.py
import os
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from src.data.io import save_output
from src.config.config import N_CLUSTERS, RANDOM_STATE, MODELS_DIR, OUTPUTS_DIR

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def train_kmeans(features: pd.DataFrame) -> KMeans:
    km = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init="auto",
    )
    km.fit(features)
    path = MODELS_DIR / "kmeans_v1.joblib"
    joblib.dump(km, path)
    print(f"[OK] Modelo KMeans guardado en {path}")
    return km


def assign_regimes(weekly: pd.DataFrame, features: pd.DataFrame, km: KMeans):
    labels = km.predict(features)
    result = weekly.copy()
    result["regime"] = labels

    # stats por régimen
    stats = (
        result.groupby("regime")["sp500_ret_1w"]
        .agg(["count", "mean", "std"])
        .rename(columns={
            "count": "n_semanas",
            "mean": "ret_1w_promedio",
            "std": "ret_1w_std",
        })
        .sort_values("ret_1w_promedio", ascending=False)
    )

    regimes_path = OUTPUTS_DIR / "macro_regimes_weekly.parquet"
    stats_path = OUTPUTS_DIR / "macro_regimes_stats.parquet"

    save_output(result, "macro_regimes_weekly")
    save_output(stats, "macro_regimes_stats")

    print(f"[OK] Regímenes guardados en {regimes_path}")
    print(f"[OK] Stats guardadas en {stats_path}")
    print("\n=== Stats por régimen ===")
    print(stats)

    return result, stats