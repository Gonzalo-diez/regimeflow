import argparse
from pathlib import Path

import pandas as pd

from src.features.build_market_ml_dataset_v1 import MarketMLDatasetConfig, build_market_ml_dataset_v1


def main(out: str, dd: float, horizons: str, include_hmm: bool, keep_tail_nans: bool):
    horizons_weeks = tuple(int(x.strip()) for x in horizons.split(",") if x.strip())
    if not horizons_weeks:
        raise ValueError("horizons must be like '4,12'")

    cfg = MarketMLDatasetConfig(
        dd_threshold=float(dd),
        horizons_weeks=horizons_weeks,  # type: ignore
        out_path=str(out),
        include_hmm_cols=include_hmm,
        drop_tail_na_targets=not keep_tail_nans,
    )

    ds = build_market_ml_dataset_v1(cfg)

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(out_path, index=False)

    print("=== Build Market Stress Dataset (v6) ===")
    print(f"[OK] Saved: {out_path}")
    print(f"[INFO] Rows: {len(ds):,} | Cols: {len(ds.columns):,}")
    for c in ds.columns:
        if c.startswith("stress_dd_"):
            print(f"[INFO] Event rate {c}: {ds[c].mean():.3%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="Output parquet path")
    p.add_argument("--dd", type=float, default=-0.10, help="Drawdown threshold (negative), e.g. -0.10")
    p.add_argument("--horizons", type=str, default="4,12", help="Comma-separated horizons, e.g. 4,12")
    p.add_argument("--no-hmm", action="store_true", help="Disable HMM features")
    p.add_argument("--keep-tail-nans", action="store_true", help="Keep NaN targets at tail")
    args = p.parse_args()

    main(
        out=args.out,
        dd=args.dd,
        horizons=args.horizons,
        include_hmm=not args.no_hmm,
        keep_tail_nans=args.keep_tail_nans,
    )