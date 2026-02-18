import argparse
from pathlib import Path

import pandas as pd


def main(overlay_path: str, out_path: str, rr: float, defn: float, off: float):
    df = pd.read_parquet(overlay_path).sort_values("date").reset_index(drop=True)

    if "overlay_regime" not in df.columns:
        raise KeyError("overlay_regime not found in overlay parquet.")

    # exposures
    exposure_map = {
        "Risk ON": 1.00,
        "Risk Reduced": float(rr),
        "Defensive": float(defn),
        "Risk OFF": float(off),
    }

    df["target_exposure_tuned"] = df["overlay_regime"].map(exposure_map)
    if df["target_exposure_tuned"].isna().any():
        missing = df[df["target_exposure_tuned"].isna()]["overlay_regime"].unique().tolist()
        raise ValueError(f"Unknown regimes found: {missing}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    last = df.iloc[-1]
    print("=== Market Stress Exposure Tune (v6) ===")
    print(f"[OK] Saved: {out_path}")
    print("")
    print("---- Exposures ----")
    print(exposure_map)
    print("")
    print("---- Latest ----")
    print({
        "date": last["date"],
        "overlay_regime": last["overlay_regime"],
        "target_exposure_tuned": float(last["target_exposure_tuned"]),
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--overlay", required=True, help="outputs/market_stress_overlay_v6.parquet")
    p.add_argument("--out", required=True, help="outputs/market_stress_overlay_tuned_v6.parquet")
    p.add_argument("--rr", type=float, default=0.85, help="Exposure for Risk Reduced")
    p.add_argument("--def", dest="defn", type=float, default=0.60, help="Exposure for Defensive")
    p.add_argument("--off", type=float, default=0.25, help="Exposure for Risk OFF")
    args = p.parse_args()

    main(args.overlay, args.out, args.rr, args.defn, args.off)
