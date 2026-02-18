import argparse
from pathlib import Path

import pandas as pd


# --- thresholds (iniciales) ---
# raw: sensible (early warning)
RAW_T1, RAW_T2, RAW_T3 = 0.15, 0.30, 0.50
# calibrated: conservador (structural risk)
CAL_T1, CAL_T2, CAL_T3 = 0.05, 0.12, 0.25


def classify(p: float, t1: float, t2: float, t3: float) -> str:
    if p < t1:
        return "Risk ON"
    elif p < t2:
        return "Risk Reduced"
    elif p < t3:
        return "Defensive"
    else:
        return "Risk OFF"


def regime_rank(regime: str) -> int:
    # peor = mayor
    return {"Risk ON": 0, "Risk Reduced": 1, "Defensive": 2, "Risk OFF": 3}[regime]


def exposure_for(regime: str) -> float:
    return {
        "Risk ON": 1.00,
        "Risk Reduced": 0.70,
        "Defensive": 0.40,
        "Risk OFF": 0.10,
    }[regime]


def main(pred_oos_path: str, calibrated_path: str, out_overlay_path: str, out_latest_csv: str):
    # OOS raw probas
    oos = pd.read_parquet(pred_oos_path)
    oos["date"] = pd.to_datetime(oos["date"])
    if "proba_stress_oos" not in oos.columns:
        raise KeyError("OOS parquet must contain 'proba_stress_oos'.")

    # calibrated probas (mergeado con target en tu script de calibración)
    cal = pd.read_parquet(calibrated_path)
    cal["date"] = pd.to_datetime(cal["date"])
    if "proba_stress_calibrated" not in cal.columns:
        raise KeyError("Calibrated parquet must contain 'proba_stress_calibrated'.")

    df = oos.merge(
        cal[["date", "proba_stress_calibrated"]],
        on="date",
        how="inner",
    ).sort_values("date").reset_index(drop=True)

    # regimes individuales
    df["overlay_raw"] = df["proba_stress_oos"].astype(float).apply(lambda p: classify(p, RAW_T1, RAW_T2, RAW_T3))
    df["overlay_cal"] = df["proba_stress_calibrated"].astype(float).apply(lambda p: classify(p, CAL_T1, CAL_T2, CAL_T3))

    # combinación: nos quedamos con el régimen más defensivo de ambos
    df["overlay_regime"] = df.apply(
        lambda r: r["overlay_raw"] if regime_rank(r["overlay_raw"]) >= regime_rank(r["overlay_cal"]) else r["overlay_cal"],
        axis=1,
    )

    df["target_exposure"] = df["overlay_regime"].apply(exposure_for)

    # guardar parquet overlay
    Path(out_overlay_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_overlay_path, index=False)

    # guardar “latest”
    last = df.iloc[-1]
    latest = pd.DataFrame([{
        "date": last["date"].date().isoformat(),
        "proba_raw_oos": float(last["proba_stress_oos"]),
        "proba_calibrated": float(last["proba_stress_calibrated"]),
        "overlay_raw": last["overlay_raw"],
        "overlay_cal": last["overlay_cal"],
        "overlay_regime": last["overlay_regime"],
        "target_exposure": float(last["target_exposure"]),
    }])

    Path(out_latest_csv).parent.mkdir(parents=True, exist_ok=True)
    latest.to_csv(out_latest_csv, index=False)

    print("=== Market Stress Overlay (v6 - combined) ===")
    print(f"[OK] Saved overlay parquet: {out_overlay_path}")
    print(f"[OK] Saved latest csv:      {out_latest_csv}")
    print("")
    print("---- Latest ----")
    print(latest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pred-oos", required=True, help="outputs/market_stress_pred_oos_v6.parquet")
    p.add_argument("--calibrated", required=True, help="outputs/market_stress_calibrated_v6.parquet")
    p.add_argument("--out-overlay", required=True, help="outputs/market_stress_overlay_v6.parquet")
    p.add_argument("--out-latest", required=True, help="outputs/market_stress_overlay_latest_v6.csv")
    args = p.parse_args()

    main(args.pred_oos, args.calibrated, args.out_overlay, args.out_latest)
