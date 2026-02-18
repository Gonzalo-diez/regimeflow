from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd

from src.config.config import PROCESSED_DIR
from src.data.io import load_features, load_processed  # si no existen, abajo te dejo fallback


# -----------------------------
# Fallbacks (por si tu io no tiene load_*)
# -----------------------------
def _fallback_load_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_parquet(path)


def _try_load_processed(name: str) -> pd.DataFrame:
    """
    Tries to load processed parquet saved by save_processed(..., name).
    If src.data.io.load_processed exists, uses it; otherwise reads parquet directly.
    """
    try:
        return load_processed(name)  # type: ignore
    except Exception:
        # common convention: PROCESSED_DIR / f"{name}.parquet"
        p = Path(PROCESSED_DIR) / f"{name}.parquet"
        return _fallback_load_parquet(p)


# -----------------------------
# Config
# -----------------------------
@dataclass(frozen=True)
class BaselineConfig:
    dataset_path: str = "data/features/market_weekly_drawdown_ml_v1_dd7.parquet"
    weekly_base_name: str = "macro_weekly_v4_base"  # produced by weekly_builder_v4.save_processed(...)
    out_path: str = "outputs/baselines_market_drawdown_v5.csv"

    # Evaluation settings
    min_history_weeks: int = 104  # start evaluating after 2y history to avoid silly thresholds
    vol_percentile: float = 0.80  # percentile for vol rule (computed from past only)

    # Rule thresholds
    drawdown_rule_threshold: float = -0.05  # if trailing drawdown_12w <= -5% -> alert

    # For lead time breach detection (must match your label definition style)
    dd_threshold: float = -0.07  # drawdown threshold used to define "breach" for lead time
    horizons_weeks: Tuple[int, int] = (4, 12)  # horizons present in dataset targets


# -----------------------------
# Metrics
# -----------------------------
def precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def false_alarms_per_year(y_true: np.ndarray, y_pred: np.ndarray, n_weeks: int) -> float:
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    years = n_weeks / 52.0 if n_weeks > 0 else 0.0
    return fp / years if years > 0 else float("nan")


# -----------------------------
# Lead time computation
# -----------------------------
def compute_breach_offset_weeks(
    price: np.ndarray,
    horizon: int,
    dd_threshold: float,
) -> np.ndarray:
    """
    For each t, find the FIRST k in [1..horizon] such that (price[t+k]/price[t]-1) <= dd_threshold.
    Returns array of offsets (k) or NaN if no breach within horizon or invalid price.
    """
    n = len(price)
    out = np.full(n, np.nan, dtype=float)

    for t in range(n):
        p0 = price[t]
        if not np.isfinite(p0) or p0 <= 0:
            continue

        end = min(n - 1, t + horizon)
        if t + 1 > end:
            continue

        breached = False
        for k in range(1, end - t + 1):
            ret = price[t + k] / p0 - 1.0
            if np.isfinite(ret) and ret <= dd_threshold:
                out[t] = float(k)
                breached = True
                break
        if not breached:
            out[t] = np.nan

    return out


def mean_lead_time_weeks(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    breach_offset: np.ndarray,
) -> float:
    """
    Mean weeks until actual breach, conditional on:
      - prediction=1
      - true label=1
      - breach_offset available
    """
    mask = (y_true == 1) & (y_pred == 1) & np.isfinite(breach_offset)
    if mask.sum() == 0:
        return float("nan")
    return float(np.nanmean(breach_offset[mask]))


# -----------------------------
# Baselines
# -----------------------------
def baseline_always0(df: pd.DataFrame) -> np.ndarray:
    return np.zeros(len(df), dtype=int)


def baseline_drawdown_rule(df: pd.DataFrame, thr: float) -> np.ndarray:
    if "drawdown_12w" not in df.columns:
        raise KeyError("drawdown_12w not found in dataset.")
    x = pd.to_numeric(df["drawdown_12w"], errors="coerce").to_numpy()
    return np.where(x <= thr, 1, 0).astype(int)


def baseline_vol_percentile_rule(
    df: pd.DataFrame,
    vol_col: str,
    percentile: float,
    min_history: int,
) -> np.ndarray:
    """
    Expanding percentile threshold using ONLY past data:
      pred[t] = 1 if vol[t] >= quantile(vol[0:t])  (t excluded)
    First `min_history` points set to 0.
    """
    if vol_col not in df.columns:
        raise KeyError(f"{vol_col} not found in dataset.")
    vol = pd.to_numeric(df[vol_col], errors="coerce").to_numpy()

    pred = np.zeros(len(df), dtype=int)
    for t in range(len(df)):
        if t < min_history:
            pred[t] = 0
            continue
        hist = vol[:t]
        hist = hist[np.isfinite(hist)]
        if len(hist) < 10:
            pred[t] = 0
            continue
        thr = np.quantile(hist, percentile)
        pred[t] = 1 if (np.isfinite(vol[t]) and vol[t] >= thr) else 0
    return pred


# -----------------------------
# Main evaluation
# -----------------------------
def load_dataset(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}")
    df = pd.read_parquet(p)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
    return df


def load_weekly_base_sp500(weekly_base_name: str) -> pd.DataFrame:
    weekly = _try_load_processed(weekly_base_name)
    # weekly may have DatetimeIndex
    if "date" not in weekly.columns:
        if isinstance(weekly.index, pd.DatetimeIndex):
            weekly = weekly.copy()
            weekly["date"] = weekly.index
        else:
            raise KeyError("weekly base has no 'date' column and index is not DatetimeIndex.")
    weekly["date"] = pd.to_datetime(weekly["date"])
    if "sp500" not in weekly.columns:
        raise KeyError("weekly base does not contain 'sp500' column needed for lead time.")
    return weekly[["date", "sp500"]].sort_values("date").reset_index(drop=True)


def evaluate_for_target(
    df: pd.DataFrame,
    weekly_sp500: pd.DataFrame,
    target_col: str,
    horizon: int,
    cfg: BaselineConfig,
) -> pd.DataFrame:
    # Align sp500 to dataset dates for breach offsets
    merged = df[["date", target_col]].merge(weekly_sp500, on="date", how="left")
    price = pd.to_numeric(merged["sp500"], errors="coerce").to_numpy()

    # breach offset computed from actual prices
    breach_offset = compute_breach_offset_weeks(
        price=price,
        horizon=horizon,
        dd_threshold=cfg.dd_threshold,
    )

    # evaluation mask (drop NaN target)
    y_true_full = pd.to_numeric(df[target_col], errors="coerce").to_numpy()
    valid = np.isfinite(y_true_full)
    y_true = y_true_full[valid].astype(int)
    n_weeks = int(valid.sum())

    # Build predictions (full length), then filter to valid
    preds: Dict[str, np.ndarray] = {
        "always_0": baseline_always0(df),
        "drawdown_rule": baseline_drawdown_rule(df, cfg.drawdown_rule_threshold),
        "vol_pctl_rule": baseline_vol_percentile_rule(df, "vol_12w", cfg.vol_percentile, cfg.min_history_weeks),
    }

    rows = []
    for name, y_pred_full in preds.items():
        y_pred = y_pred_full[valid].astype(int)

        prec, rec, f1 = precision_recall_f1(y_true, y_pred)
        fa_py = false_alarms_per_year(y_true, y_pred, n_weeks=n_weeks)

        # Lead time: need breach_offset filtered same way
        lead = mean_lead_time_weeks(
            y_true=y_true,
            y_pred=y_pred,
            breach_offset=breach_offset[valid],
        )

        rows.append(
            {
                "target": target_col,
                "horizon_weeks": horizon,
                "baseline": name,
                "n_weeks": n_weeks,
                "event_rate": float(y_true.mean()) if n_weeks > 0 else float("nan"),
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "false_alarms_per_year": fa_py,
                "mean_lead_time_weeks": lead,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate simple baselines for market drawdown stress targets.")
    ap.add_argument("--dataset", type=str, default=BaselineConfig().dataset_path)
    ap.add_argument("--weekly-base-name", type=str, default=BaselineConfig().weekly_base_name)
    ap.add_argument("--out", type=str, default=BaselineConfig().out_path)

    ap.add_argument("--min-history", type=int, default=BaselineConfig().min_history_weeks)
    ap.add_argument("--vol-pctl", type=float, default=BaselineConfig().vol_percentile)
    ap.add_argument("--dd-thr", type=float, default=BaselineConfig().dd_threshold)
    ap.add_argument("--dd-rule", type=float, default=BaselineConfig().drawdown_rule_threshold)

    args = ap.parse_args()

    cfg = BaselineConfig(
        dataset_path=args.dataset,
        weekly_base_name=args.weekly_base_name,
        out_path=args.out,
        min_history_weeks=int(args.min_history),
        vol_percentile=float(args.vol_pctl),
        dd_threshold=float(args.dd_thr),
        drawdown_rule_threshold=float(args.dd_rule),
    )

    df = load_dataset(cfg.dataset_path)
    weekly_sp500 = load_weekly_base_sp500(cfg.weekly_base_name)

    # Identify targets automatically: columns starting with "stress_dd_"
    target_cols = [c for c in df.columns if c.startswith("stress_dd_")]
    if not target_cols:
        raise ValueError("No targets found (expected columns starting with 'stress_dd_').")

    # Parse horizon from target col name like "stress_dd_7_12w"
    results = []
    for tcol in target_cols:
        # crude parse: last chunk endswith 'w'
        try:
            horizon = int(tcol.split("_")[-1].replace("w", ""))
        except Exception:
            # if parse fails, skip
            continue
        results.append(evaluate_for_target(df, weekly_sp500, tcol, horizon, cfg))

    out_df = pd.concat(results, ignore_index=True).sort_values(["target", "baseline"]).reset_index(drop=True)

    out_path = Path(cfg.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    # Print summary
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 50)
    print("=== Baseline evaluation (market drawdown) ===")
    print(f"[OK] Dataset: {cfg.dataset_path}")
    print(f"[OK] Weekly base: {cfg.weekly_base_name}")
    print(f"[OK] Saved: {out_path}")
    print("")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()