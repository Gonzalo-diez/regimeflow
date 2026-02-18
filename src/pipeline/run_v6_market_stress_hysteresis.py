import argparse
from pathlib import Path

import pandas as pd


# orden de severidad (0 = mejor, 3 = peor)
REGIME_ORDER = {
    "Risk ON": 0,
    "Risk Reduced": 1,
    "Defensive": 2,
    "Risk OFF": 3,
}

ORDER_TO_REGIME = {v: k for k, v in REGIME_ORDER.items()}

EXPOSURE = {
    "Risk ON": 1.00,
    "Risk Reduced": 0.70,
    "Defensive": 0.40,
    "Risk OFF": 0.10,
}


def apply_hysteresis(regimes: pd.Series, confirm_weeks: int) -> pd.Series:
    """
    - Empeorar régimen: inmediato (1 semana)
    - Mejorar régimen: requiere confirm_weeks consecutivas
    """
    out = []
    current = REGIME_ORDER[regimes.iloc[0]]
    improve_count = 0

    for r in regimes:
        target = REGIME_ORDER[r]

        if target > current:
            # empeora → inmediato
            current = target
            improve_count = 0

        elif target < current:
            # mejora → requiere confirmación
            improve_count += 1
            if improve_count >= confirm_weeks:
                current = target
                improve_count = 0
        else:
            improve_count = 0

        out.append(ORDER_TO_REGIME[current])

    return pd.Series(out, index=regimes.index)


def main(overlay_path: str, out_path: str, confirm_weeks: int):
    df = pd.read_parquet(overlay_path)

    if "overlay_regime" not in df.columns:
        raise KeyError("overlay_regime not found in overlay parquet.")

    df = df.sort_values("date").reset_index(drop=True)

    df["overlay_regime_h"] = apply_hysteresis(
        df["overlay_regime"],
        confirm_weeks=confirm_weeks,
    )

    df["target_exposure_h"] = df["overlay_regime_h"].map(EXPOSURE)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    last = df.iloc[-1]
    print("=== Market Stress Overlay with Hysteresis (v6) ===")
    print(f"[OK] Saved: {out_path}")
    print("")
    print("---- Latest ----")
    print({
        "date": last["date"],
        "raw_regime": last["overlay_regime"],
        "hysteresis_regime": last["overlay_regime_h"],
        "target_exposure_h": last["target_exposure_h"],
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--overlay", required=True, help="outputs/market_stress_overlay_v6.parquet")
    p.add_argument("--out", required=True, help="outputs/market_stress_overlay_h_v6.parquet")
    p.add_argument("--confirm-weeks", type=int, default=3, help="Weeks to confirm improvement (2–4 typical)")
    args = p.parse_args()

    main(args.overlay, args.out, args.confirm_weeks)
