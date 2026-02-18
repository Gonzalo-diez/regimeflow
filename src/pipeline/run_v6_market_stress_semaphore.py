import argparse
from pathlib import Path

import pandas as pd
from src.features.semaphore import generate_semaphore_signal, plot_stress_semaphore


def main(pred_path: str, output_csv: str, threshold: float = 0.67, no_plot: bool = False):
    df = pd.read_parquet(pred_path)

    if "proba_stress" not in df.columns:
        raise KeyError("Prediction parquet must contain 'proba_stress'.")

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])

    last = df.iloc[-1]
    proba = float(last["proba_stress"])
    date = last["date"].date().isoformat() if "date" in df.columns else None

    signal = generate_semaphore_signal(proba, threshold)

    out = {
        "date": date,
        "proba": proba,
        "threshold": float(threshold),
        "signal": signal,
    }

    out_df = pd.DataFrame([out])
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)

    if not no_plot:
        plot_stress_semaphore(proba, threshold)

    print("=== Market Stress Semaphore (v6) ===")
    print(out_df)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True, help="Parquet output from run_v6_market_stress_forecast.py")
    p.add_argument("--output", required=True, help="CSV output path")
    p.add_argument("--threshold", type=float, default=0.67)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()

    main(args.pred, args.output, args.threshold, args.no_plot)
