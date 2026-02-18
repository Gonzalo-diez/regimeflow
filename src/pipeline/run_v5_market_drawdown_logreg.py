from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from src.config.config import PROCESSED_DIR
from src.data.io import load_processed  # existe en tu repo (lo usaste en baselines)


# -----------------------------
# Config
# -----------------------------
@dataclass(frozen=True)
class LogRegConfig:
    dataset_path: str = "data/features/market_weekly_drawdown_ml_v1_dd7.parquet"
    weekly_base_name: str = "macro_weekly_v4_base"
    out_path: str = "outputs/market_drawdown_logreg_v5.csv"

    target: str = "stress_dd_7_12w"

    # time-series split config
    initial_train_weeks: int = 520   # 10 años aprox
    test_weeks: int = 52             # 1 año por fold
    step_weeks: int = 52             # avanzar 1 año

    # classification threshold for probabilities
    proba_threshold: float = 0.50

    # vol baseline (same as baselines runner)
    vol_percentile: float = 0.80
    min_history_weeks: int = 104

    # Lead time breach detection (must match target idea)
    dd_threshold: float = -0.07


# -----------------------------
# Utils
# -----------------------------
def load_dataset(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}")
    df = pd.read_parquet(p)
    if "date" not in df.columns:
        raise KeyError("Dataset must contain 'date' column.")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def load_weekly_sp500(weekly_base_name: str) -> pd.DataFrame:
    weekly = load_processed(weekly_base_name)
    if "date" not in weekly.columns:
        if isinstance(weekly.index, pd.DatetimeIndex):
            weekly = weekly.copy()
            weekly["date"] = weekly.index
        else:
            raise KeyError("weekly base has no 'date' column and index is not DatetimeIndex.")
    weekly["date"] = pd.to_datetime(weekly["date"])
    if "sp500" not in weekly.columns:
        raise KeyError("weekly base must include 'sp500' for lead time.")
    return weekly[["date", "sp500"]].sort_values("date").reset_index(drop=True)


def infer_feature_cols(df: pd.DataFrame) -> List[str]:
    # keep non-target numeric columns (avoid date + targets)
    exclude = {"date"}
    exclude.update([c for c in df.columns if c.startswith("stress_dd_")])
    cols = []
    for c in df.columns:
        if c in exclude:
            continue
        # keep only numeric
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    if not cols:
        raise ValueError("No numeric feature columns found.")
    return cols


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


def compute_breach_offset_weeks(price: np.ndarray, horizon: int, dd_threshold: float) -> np.ndarray:
    n = len(price)
    out = np.full(n, np.nan, dtype=float)
    for t in range(n):
        p0 = price[t]
        if not np.isfinite(p0) or p0 <= 0:
            continue
        end = min(n - 1, t + horizon)
        if t + 1 > end:
            continue
        for k in range(1, end - t + 1):
            ret = price[t + k] / p0 - 1.0
            if np.isfinite(ret) and ret <= dd_threshold:
                out[t] = float(k)
                break
    return out


def mean_lead_time_weeks(y_true: np.ndarray, y_pred: np.ndarray, breach_offset: np.ndarray) -> float:
    mask = (y_true == 1) & (y_pred == 1) & np.isfinite(breach_offset)
    if mask.sum() == 0:
        return float("nan")
    return float(np.nanmean(breach_offset[mask]))


def baseline_vol_percentile_rule(
    vol: np.ndarray,
    percentile: float,
    min_history: int,
) -> np.ndarray:
    pred = np.zeros(len(vol), dtype=int)
    for t in range(len(vol)):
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


def parse_horizon_from_target(target: str) -> int:
    # expects ..._{H}w at end
    try:
        return int(target.split("_")[-1].replace("w", ""))
    except Exception as e:
        raise ValueError(f"Cannot parse horizon from target '{target}'") from e


# -----------------------------
# Walk-forward splits
# -----------------------------
def walk_forward_splits(n: int, initial_train: int, test: int, step: int):
    start_test = initial_train
    while start_test + test <= n:
        train_idx = np.arange(0, start_test)
        test_idx = np.arange(start_test, start_test + test)
        yield train_idx, test_idx
        start_test += step


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser(description="Walk-forward Logistic Regression for market drawdown stress targets.")
    ap.add_argument("--dataset", type=str, default=LogRegConfig().dataset_path)
    ap.add_argument("--target", type=str, default=LogRegConfig().target)
    ap.add_argument("--out", type=str, default=LogRegConfig().out_path)

    ap.add_argument("--initial-train-weeks", type=int, default=LogRegConfig().initial_train_weeks)
    ap.add_argument("--test-weeks", type=int, default=LogRegConfig().test_weeks)
    ap.add_argument("--step-weeks", type=int, default=LogRegConfig().step_weeks)
    ap.add_argument("--threshold", type=float, default=LogRegConfig().proba_threshold)

    ap.add_argument("--vol-pctl", type=float, default=LogRegConfig().vol_percentile)
    ap.add_argument("--min-history", type=int, default=LogRegConfig().min_history_weeks)
    ap.add_argument("--weekly-base-name", type=str, default=LogRegConfig().weekly_base_name)
    ap.add_argument("--dd-thr", type=float, default=LogRegConfig().dd_threshold)

    args = ap.parse_args()

    cfg = LogRegConfig(
        dataset_path=args.dataset,
        target=args.target,
        out_path=args.out,
        initial_train_weeks=int(args.initial_train_weeks),
        test_weeks=int(args.test_weeks),
        step_weeks=int(args.step_weeks),
        proba_threshold=float(args.threshold),
        vol_percentile=float(args.vol_pctl),
        min_history_weeks=int(args.min_history),
        weekly_base_name=str(args.weekly_base_name),
        dd_threshold=float(args.dd_thr),
    )

    df = load_dataset(cfg.dataset_path)
    if cfg.target not in df.columns:
        raise KeyError(f"Target '{cfg.target}' not found. Available targets: {[c for c in df.columns if c.startswith('stress_dd_')]}")

    # Keep only rows where target is defined
    df = df.dropna(subset=[cfg.target]).reset_index(drop=True)

    feature_cols = infer_feature_cols(df)
    X = df[feature_cols].copy()
    y = pd.to_numeric(df[cfg.target], errors="coerce").astype(int).to_numpy()

    # For lead time
    weekly_sp500 = load_weekly_sp500(cfg.weekly_base_name)
    merged = df[["date"]].merge(weekly_sp500, on="date", how="left")
    price = pd.to_numeric(merged["sp500"], errors="coerce").to_numpy()

    horizon = parse_horizon_from_target(cfg.target)
    breach_offset = compute_breach_offset_weeks(price=price, horizon=horizon, dd_threshold=cfg.dd_threshold)

    # Baseline vol rule uses vol_12w from dataset (must exist)
    if "vol_12w" not in df.columns:
        raise KeyError("vol_12w not found in dataset; needed for baseline comparison.")
    vol = pd.to_numeric(df["vol_12w"], errors="coerce").to_numpy()
    base_pred_full = baseline_vol_percentile_rule(vol, cfg.vol_percentile, cfg.min_history_weeks)

    # Model pipeline (scaler fit on train only per split)
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("clf", LogisticRegression(
                solver="liblinear",
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            )),
        ]
    )

    # Walk-forward evaluation
    rows = []
    n = len(df)
    splits = list(walk_forward_splits(n, cfg.initial_train_weeks, cfg.test_weeks, cfg.step_weeks))
    if not splits:
        raise ValueError(f"No walk-forward splits possible with n={n}, initial_train={cfg.initial_train_weeks}, test={cfg.test_weeks}.")

    for fold, (tr, te) in enumerate(splits, start=1):
        X_tr = X.iloc[tr].to_numpy()
        y_tr = y[tr]
        X_te = X.iloc[te].to_numpy()
        y_te = y[te]

        # Fit model
        model.fit(X_tr, y_tr)

        # Predict probabilities
        proba = model.predict_proba(X_te)[:, 1]
        pred = (proba >= cfg.proba_threshold).astype(int)

        # Baseline predictions for same test window
        base_pred = base_pred_full[te].astype(int)

        # Metrics
        prec, rec, f1 = precision_recall_f1(y_te, pred)
        fa_py = false_alarms_per_year(y_te, pred, n_weeks=len(te))
        lead = mean_lead_time_weeks(y_te, pred, breach_offset[te])

        b_prec, b_rec, b_f1 = precision_recall_f1(y_te, base_pred)
        b_fa_py = false_alarms_per_year(y_te, base_pred, n_weeks=len(te))
        b_lead = mean_lead_time_weeks(y_te, base_pred, breach_offset[te])

        rows.append(
            {
                "fold": fold,
                "test_start": df.loc[te[0], "date"].date().isoformat(),
                "test_end": df.loc[te[-1], "date"].date().isoformat(),
                "target": cfg.target,
                "horizon_weeks": horizon,
                "n_test_weeks": len(te),
                "event_rate_test": float(y_te.mean()),

                "model_threshold": cfg.proba_threshold,
                "model_precision": prec,
                "model_recall": rec,
                "model_f1": f1,
                "model_false_alarms_per_year": fa_py,
                "model_mean_lead_time_weeks": lead,

                "baseline": f"vol_pctl_{int(cfg.vol_percentile*100)}",
                "base_precision": b_prec,
                "base_recall": b_rec,
                "base_f1": b_f1,
                "base_false_alarms_per_year": b_fa_py,
                "base_mean_lead_time_weeks": b_lead,
            }
        )

    out_df = pd.DataFrame(rows)

    # Aggregate summary (weighted by test weeks)
    w = out_df["n_test_weeks"].to_numpy()

    def wavg(col: str) -> float:
        x = out_df[col].to_numpy(dtype=float)
        if np.all(~np.isfinite(x)):
            return float("nan")
        return float(np.nansum(x * w) / np.nansum(w))

    summary = {
        "target": cfg.target,
        "horizon_weeks": horizon,
        "folds": len(out_df),
        "total_test_weeks": int(out_df["n_test_weeks"].sum()),
        "avg_event_rate_test": float(np.average(out_df["event_rate_test"], weights=w)),

        "model_threshold": cfg.proba_threshold,
        "model_precision_wavg": wavg("model_precision"),
        "model_recall_wavg": wavg("model_recall"),
        "model_f1_wavg": wavg("model_f1"),
        "model_false_alarms_per_year_wavg": wavg("model_false_alarms_per_year"),
        "model_mean_lead_time_weeks_wavg": wavg("model_mean_lead_time_weeks"),

        "baseline": out_df["baseline"].iloc[0],
        "base_precision_wavg": wavg("base_precision"),
        "base_recall_wavg": wavg("base_recall"),
        "base_f1_wavg": wavg("base_f1"),
        "base_false_alarms_per_year_wavg": wavg("base_false_alarms_per_year"),
        "base_mean_lead_time_weeks_wavg": wavg("base_mean_lead_time_weeks"),
    }
    summary_df = pd.DataFrame([summary])

    # Save
    out_path = Path(cfg.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    # Print
    pd.set_option("display.width", 180)
    pd.set_option("display.max_columns", 80)

    print("=== Walk-forward Logistic Regression (market drawdown) ===")
    print(f"[OK] Dataset: {cfg.dataset_path}")
    print(f"[OK] Target: {cfg.target}")
    print(f"[OK] Saved folds: {out_path}")
    print("")
    print("---- Summary (weighted across folds) ----")
    print(summary_df.to_string(index=False))
    print("")
    print("---- Per-fold ----")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()