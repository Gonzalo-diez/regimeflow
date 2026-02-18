import argparse
import pandas as pd
from src.features.semaphore import generate_semaphore_signal, plot_stress_semaphore


def load_data(dataset_path: str) -> pd.DataFrame:
    return pd.read_parquet(dataset_path)


def main(dataset_path: str, output_path: str, threshold: float = 0.67):
    df = load_data(dataset_path)

    if "proba" not in df.columns:
        raise ValueError("El dataset no contiene la columna 'proba'")

    # 👉 usar SOLO la última observación
    last_row = df.iloc[-1]
    proba = float(last_row["proba"])

    signal = generate_semaphore_signal(proba, threshold)

    result = {
        "proba": proba,
        "threshold": threshold,
        "signal": signal
    }

    out_df = pd.DataFrame([result])
    out_df.to_csv(output_path, index=False)

    # visual
    plot_stress_semaphore(proba, threshold)

    print("=== Market Stress Semaphore ===")
    print(out_df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=0.67)

    args = parser.parse_args()
    main(args.dataset, args.output, args.threshold)
