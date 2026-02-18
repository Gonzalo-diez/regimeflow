import argparse
from src.features.build_market_ml_dataset_v2 import build_market_ml_dataset_v2

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-weekly", required=True)
    p.add_argument("--macro", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    build_market_ml_dataset_v2(
        base_weekly_path=args.base_weekly,
        macro_path=args.macro,
        out_path=args.out,
    )
