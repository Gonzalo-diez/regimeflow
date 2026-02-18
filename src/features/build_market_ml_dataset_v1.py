from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from src.features.market_targets_drawdown import add_drawdown_targets
from src.features.weekly_builder_v4 import build_weekly_v4


# -----------------------------
# Config
# -----------------------------

@dataclass(frozen=True)
class MarketMLDatasetConfig:
    # Core
    price_col: str = "sp500"
    date_col: str = "date"

    # Targets
    dd_threshold: float = -0.10
    horizons_weeks: tuple[int, int] = (4, 12)

    # Output
    out_path: str = "data/features/market_weekly_drawdown_ml_v1.parquet"

    # Safety: drop last H rows where target is NaN
    drop_tail_na_targets: bool = True

    # Optional: include HMM market regime features if they exist in weekly df
    include_hmm_cols: bool = True

    # Feature engineering
    add_basic_market_features: bool = True


# -----------------------------
# Helpers
# -----------------------------

def _ensure_dir(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


def _pick_existing(df: pd.DataFrame, cols: Sequence[str]) -> list[str]:
    return [c for c in cols if c in df.columns]


def _safe_pct_change(s: pd.Series, periods: int) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").astype(float)
    return s.pct_change(periods=periods)


def _realized_vol_from_returns(r: pd.Series, window: int) -> pd.Series:
    # Weekly returns -> realized vol in "weekly units".
    # If you want annualized: multiply by sqrt(52) downstream.
    r = pd.to_numeric(r, errors="coerce").astype(float)
    return r.rolling(window=window, min_periods=window).std()


def add_basic_market_features(
    df: pd.DataFrame,
    price_col: str = "sp500",
) -> pd.DataFrame:
    """
    Minimal, robust feature set (v1):
      - Returns (1w, 4w, 12w)
      - Realized vol (4w, 12w)
      - Trailing drawdown (12w) from rolling peak
      - Moving-average slopes (12w, 26w) via simple difference

    This is intentionally small. Add later only if baselines are beaten.
    """
    out = df.copy()
    px = pd.to_numeric(out[price_col], errors="coerce").astype(float)

    # Returns
    out["ret_1w"] = _safe_pct_change(px, 1)
    out["ret_4w"] = _safe_pct_change(px, 4)
    out["ret_12w"] = _safe_pct_change(px, 12)

    # Volatility of weekly returns
    out["vol_4w"] = _realized_vol_from_returns(out["ret_1w"], 4)
    out["vol_12w"] = _realized_vol_from_returns(out["ret_1w"], 12)

    # Trailing drawdown (12w): current / rolling max - 1
    roll_max_12 = px.rolling(window=12, min_periods=12).max()
    out["drawdown_12w"] = (px / roll_max_12) - 1.0

    # Simple moving averages + slope proxy
    ma_12 = px.rolling(window=12, min_periods=12).mean()
    ma_26 = px.rolling(window=26, min_periods=26).mean()

    # Slope proxy: difference vs value 4 weeks ago (less noisy than 1w)
    out["ma_12w_slope"] = ma_12.diff(4)
    out["ma_26w_slope"] = ma_26.diff(4)

    return out


def build_market_ml_dataset_v1(
    cfg: MarketMLDatasetConfig,
) -> pd.DataFrame:
    """
    Builds a weekly ML dataset for market drawdown stress prediction:
      - weekly base (from build_weekly_v4)
      - adds basic market features (v1) if enabled
      - adds drawdown stress targets: stress_dd_10_4w, stress_dd_10_12w
      - selects a clean set of columns and returns df ready for training
    """
    # 1) Get weekly data (your existing v4 builder)
    weekly_out = build_weekly_v4()

    # build_weekly_v4 puede devolver DataFrame o (weekly_df, ...)
    if isinstance(weekly_out, tuple):
        weekly = weekly_out[0]
    else:
        weekly = weekly_out


    if cfg.date_col not in weekly.columns:
        # If v4 uses index as date, try to recover:
        if isinstance(weekly.index, pd.DatetimeIndex):
            weekly = weekly.copy()
            weekly[cfg.date_col] = weekly.index
        else:
            raise KeyError(
                f"weekly does not contain date_col='{cfg.date_col}' and index is not DatetimeIndex"
            )

    # Sort by date for correct rolling/shift behavior
    weekly = weekly.sort_values(cfg.date_col).reset_index(drop=True)

    # 2) Minimal features
    if cfg.add_basic_market_features:
        if cfg.price_col not in weekly.columns:
            raise KeyError(
                f"price_col='{cfg.price_col}' not found. "
                f"Available columns sample: {list(weekly.columns)[:25]}"
            )
        weekly = add_basic_market_features(weekly, price_col=cfg.price_col)

    # 3) Targets (drawdown stress)
    weekly = add_drawdown_targets(
        weekly,
        price_col=cfg.price_col,
        horizons_weeks=cfg.horizons_weeks,
        dd_threshold=cfg.dd_threshold,
        date_col=cfg.date_col,
    )

    # Target column names created by add_drawdown_targets
    thr_pct = int(round(abs(cfg.dd_threshold) * 100))
    target_cols = [f"stress_dd_{thr_pct}_{h}w" for h in cfg.horizons_weeks]

    # 4) Choose feature columns (small, robust, no leakage-by-definition)
    # NOTE: We intentionally do NOT include the raw price level as a feature in v1.
    base_feature_cols = [
        "ret_1w",
        "ret_4w",
        "ret_12w",
        "vol_4w",
        "vol_12w",
        "drawdown_12w",
        "ma_12w_slope",
        "ma_26w_slope",
    ]
    feature_cols = _pick_existing(weekly, base_feature_cols)

    # Optional: include HMM market regime columns if present
    hmm_cols = []
    if cfg.include_hmm_cols:
        candidates = [
            "regime_mkt_v4",
            "regime_mkt_conf_v4",
            "regime_market_v4",
            "regime_market_conf_v4",
            "market_regime_v4",
            "market_regime_conf_v4",
        ]
        hmm_cols = _pick_existing(weekly, candidates)

        # If you store posteriors per-state, include them too (common pattern)
        posterior_cols = [c for c in weekly.columns if c.startswith("mkt_post_")]
        hmm_cols += posterior_cols

    # 5) Assemble final dataset
    keep_cols = [cfg.date_col] + feature_cols + hmm_cols + target_cols

    ds = weekly[keep_cols].copy()

    # Clean obvious infinities
    for c in feature_cols:
        ds[c] = pd.to_numeric(ds[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

    # Optionally drop rows where targets are NaN (tail + any invalid price rows)
    if cfg.drop_tail_na_targets:
        ds = ds.dropna(subset=target_cols).reset_index(drop=True)

    return ds


# -----------------------------
# CLI
# -----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build Market ML Dataset v1 (weekly) with drawdown stress targets."
    )
    p.add_argument("--out", type=str, default=MarketMLDatasetConfig().out_path)
    p.add_argument("--dd", type=float, default=MarketMLDatasetConfig().dd_threshold, help="Drawdown threshold (negative), e.g. -0.10")
    p.add_argument("--horizons", type=str, default="4,12", help="Comma-separated horizons in weeks, e.g. 4,12")
    p.add_argument("--no-hmm", action="store_true", help="Do not include HMM columns even if present")
    p.add_argument("--no-basic-features", action="store_true", help="Do not add basic market features (assumes they already exist)")
    p.add_argument("--keep-tail-nans", action="store_true", help="Keep rows with NaN targets (tail) instead of dropping")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    horizons = tuple(int(x.strip()) for x in args.horizons.split(",") if x.strip())
    if len(horizons) == 0:
        raise ValueError("At least one horizon is required, e.g. --horizons 4,12")

    cfg = MarketMLDatasetConfig(
        dd_threshold=float(args.dd),
        horizons_weeks=horizons,  # type: ignore
        out_path=str(args.out),
        include_hmm_cols=not args.no_hmm,
        add_basic_market_features=not args.no_basic_features,
        drop_tail_na_targets=not args.keep_tail_nans,
    )

    ds = build_market_ml_dataset_v1(cfg)

    out_path = Path(cfg.out_path)
    _ensure_dir(out_path)
    ds.to_parquet(out_path, index=False)

    # Minimal run summary
    thr_pct = int(round(abs(cfg.dd_threshold) * 100))
    target_cols = [f"stress_dd_{thr_pct}_{h}w" for h in cfg.horizons_weeks]
    print("=== Market ML Dataset v1 built ===")
    print(f"[OK] Saved: {out_path}")
    print(f"[INFO] Rows: {len(ds):,} | Cols: {len(ds.columns):,}")
    for tcol in target_cols:
        rate = ds[tcol].mean()
        print(f"[INFO] Event rate {tcol}: {rate:.3%}")


if __name__ == "__main__":
    main()