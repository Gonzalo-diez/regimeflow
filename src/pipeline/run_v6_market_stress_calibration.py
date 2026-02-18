import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss


def main(pred_oos_path: str, dataset_path: str, target: str, out_calibrated: str):
    # Cargar OOS predictions
    pred = pd.read_parquet(pred_oos_path)
    pred["date"] = pd.to_datetime(pred["date"])

    # Cargar dataset con target real
    df = pd.read_parquet(dataset_path)
    df["date"] = pd.to_datetime(df["date"])

    if target not in df.columns:
        raise KeyError(f"Target '{target}' not found in dataset.")

    # Merge OOS proba con target real
    merged = pred.merge(df[["date", target]], on="date", how="inner")
    merged = merged.dropna(subset=["proba_stress_oos", target])

    y_true = merged[target].astype(int).to_numpy()
    p_raw = merged["proba_stress_oos"].astype(float).to_numpy()

    if y_true.sum() < 10:
        raise ValueError("Too few positive events for reliable calibration.")

    # Isotonic calibration
    iso = IsotonicRegression(out_of_bounds="clip")
    p_cal = iso.fit_transform(p_raw, y_true)

    merged["proba_stress_calibrated"] = p_cal

    # Métricas antes y después
    brier_raw = brier_score_loss(y_true, p_raw)
    brier_cal = brier_score_loss(y_true, p_cal)

    Path(out_calibrated).parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out_calibrated, index=False)

    print("=== Market Stress Calibration (Isotonic) ===")
    print(f"[OK] Saved calibrated probs: {out_calibrated}")
    print("")
    print("---- Brier Score ----")
    print(f"raw:        {brier_raw:.4f}")
    print(f"calibrated: {brier_cal:.4f}")
    print(f"improvement:{(brier_raw - brier_cal):.4f}")

    # Mostrar última lectura
    last = merged.iloc[-1]
    print("")
    print("---- Latest ----")
    print(f"date:   {last['date'].date().isoformat()}")
    print(f"raw:    {last['proba_stress_oos']:.4f}")
    print(f"calibr: {last['proba_stress_calibrated']:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pred-oos", required=True, help="outputs/market_stress_pred_oos_v6.parquet")
    p.add_argument("--dataset", required=True, help="data/features/market_weekly_stress_v6.parquet")
    p.add_argument("--target", default="stress_dd_10_12w")
    p.add_argument("--out", required=True, help="outputs/market_stress_calibrated_v6.parquet")
    args = p.parse_args()

    main(
        pred_oos_path=args.pred_oos,
        dataset_path=args.dataset,
        target=args.target,
        out_calibrated=args.out,
    )
