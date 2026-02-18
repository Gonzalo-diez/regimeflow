# src/pipeline/run_v1_kmeans.py
from src.data.downloader import build_raw_dataset
from src.features.weekly_builder import build_weekly_features
from src.models.kmeans_regimes import train_kmeans, assign_regimes
from src.config.config import RAW_DIR


def main():
    print("=== RegimeFlow v1 – Pipeline KMeans ===")

    # 1) datos crudos combinados
    path = RAW_DIR / "macro_with_sp500_daily.parquet"
    if path.exists():
        print(f"[OK] Usando dataset diario existente en {path}")
    else:
        build_raw_dataset()

    # 2) features
    weekly, features, _ = build_weekly_features()

    # 3) modelo
    km = train_kmeans(features)

    # 4) asignar regímenes + stats
    assign_regimes(weekly, features, km)

    print("\n✅ Pipeline v1 terminado.")


if __name__ == "__main__":
    main()