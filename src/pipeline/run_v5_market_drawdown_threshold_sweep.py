from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.io import load_processed


@dataclass(frozen=True)
class SweepConfig:
    dataset_path: str = "data/features/market_weekly_drawdown_ml_v1_dd7.parquet"
    weekly_base_name: str = "macro_weekly_v4_base"
    out_path: str = "outputs/market_drawdown_threshold_sweep_v6.csv"

    target: str = "stress_dd_7_12w"
    initial_train_weeks: int = 520
    test_weeks: int = 52
    step_weeks: int = 52

    dd_threshold: float = -0.07

    # thresholds to evaluate
    thr_start: float = 0.15
    thr_end: float = 0.85
    thr_step: float = 0.02

    # constraint defaults (for picking "best")
    max_false_alarms_per_year: float = 4.0
    min_recall: float = 0.45


def load_dataset(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}")
    df = pd.read_parquet(p)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def load_weekly_sp500(name: str) -> pd.DataFrame:
    weekly = load_processed(name)
    if "date" not in weekly.columns:
        if isinstance(weekly.index, pd.DatetimeIndex):
            weekly = weekly.copy()
            weekly["date"] = weekly.index
        else:
            raise KeyError("weekly base has no 'date' column and index is not DatetimeIndex.")
    weekly["date"] = pd.to_datetime(weekly["date"])
    if "sp500" not in weekly.columns:
        raise KeyError("weekly base must include 'sp500'")
    return weekly[["date", "sp500"]].sort_values("date").reset_index(drop=True)


def infer_feature_cols(df: pd.DataFrame) -> List[str]:
    exclude = {"date"}
    exclude.update([c for c in df.columns if c.startswith("stress_dd_")])
    cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    if not cols:
        raise ValueError("No numeric feature columns found.")
    return cols


def walk_forward_splits(n: int, initial_train: int, test: int, step: int):
    start = initial_train
    while start + test <= n:
        tr = np.arange(0, start)
        te = np.arange(start, start + test)
        yield tr, te
        start += step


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


def parse_horizon_from_target(target: str) -> int:
    return int(target.split("_")[-1].replace("w", ""))


def main():
    ap = argparse.ArgumentParser(description="Threshold sweep for market drawdown logistic regression (walk-forward).")
    ap.add_argument("--dataset", type=str, default=SweepConfig().dataset_path)
    ap.add_argument("--target", type=str, default=SweepConfig().target)
    ap.add_argument("--out", type=str, default=SweepConfig().out_path)

    ap.add_argument("--initial-train-weeks", type=int, default=SweepConfig().initial_train_weeks)
    ap.add_argument("--test-weeks", type=int, default=SweepConfig().test_weeks)
    ap.add_argument("--step-weeks", type=int, default=SweepConfig().step_weeks)

    ap.add_argument("--thr-start", type=float, default=SweepConfig().thr_start)
    ap.add_argument("--thr-end", type=float, default=SweepConfig().thr_end)
    ap.add_argument("--thr-step", type=float, default=SweepConfig().thr_step)

    ap.add_argument("--weekly-base-name", type=str, default=SweepConfig().weekly_base_name)
    ap.add_argument("--dd-thr", type=float, default=SweepConfig().dd_threshold)

    ap.add_argument("--max-fa", type=float, default=SweepConfig().max_false_alarms_per_year)
    ap.add_argument("--min-recall", type=float, default=SweepConfig().min_recall)

    args = ap.parse_args()

    cfg = SweepConfig(
        dataset_path=args.dataset,
        target=args.target,
        out_path=args.out,
        initial_train_weeks=int(args.initial_train_weeks),
        test_weeks=int(args.test_weeks),
        step_weeks=int(args.step_weeks),
        thr_start=float(args.thr_start),
        thr_end=float(args.thr_end),
        thr_step=float(args.thr_step),
        weekly_base_name=str(args.weekly_base_name),
        dd_threshold=float(args.dd_thr),
        max_false_alarms_per_year=float(args.max_fa),
        min_recall=float(args.min_recall),
    )

    df = load_dataset(cfg.dataset_path)
    if cfg.target not in df.columns:
        raise KeyError(f"Target '{cfg.target}' not found in dataset.")

    df = df.dropna(subset=[cfg.target]).reset_index(drop=True)
    feature_cols = infer_feature_cols(df)

    X = df[feature_cols].to_numpy()
    y = pd.to_numeric(df[cfg.target], errors="coerce").astype(int).to_numpy()

    weekly_sp500 = load_weekly_sp500(cfg.weekly_base_name)
    merged = df[["date"]].merge(weekly_sp500, on="date", how="left")
    price = pd.to_numeric(merged["sp500"], errors="coerce").to_numpy()

    horizon = parse_horizon_from_target(cfg.target)
    breach_offset = compute_breach_offset_weeks(price=price, horizon=horizon, dd_threshold=cfg.dd_threshold)

    splits = list(walk_forward_splits(len(df), cfg.initial_train_weeks, cfg.test_weeks, cfg.step_weeks))
    if not splits:
        raise ValueError("No splits possible. Reduce initial_train_weeks or test_weeks.")

    # Model (same as logreg runner)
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

    # Collect per-fold probabilities once (so sweep is cheap)
    all_test_idx = []
    all_test_proba = []
    all_test_y = []
    all_test_breach = []

    for tr, te in splits:
        model.fit(X[tr], y[tr])
        proba = model.predict_proba(X[te])[:, 1]
        all_test_idx.append(te)
        all_test_proba.append(proba)
        all_test_y.append(y[te])
        all_test_breach.append(breach_offset[te])

    proba_full = np.concatenate(all_test_proba)
    y_full = np.concatenate(all_test_y).astype(int)
    breach_full = np.concatenate(all_test_breach)
    n_weeks = len(y_full)

    thresholds = np.arange(cfg.thr_start, cfg.thr_end + 1e-9, cfg.thr_step)

    rows = []
    for thr in thresholds:
        pred = (proba_full >= thr).astype(int)

        prec, rec, f1 = precision_recall_f1(y_full, pred)
        fa_py = false_alarms_per_year(y_full, pred, n_weeks=n_weeks)
        lead = mean_lead_time_weeks(y_full, pred, breach_full)

        rows.append(
            {
                "target": cfg.target,
                "horizon_weeks": horizon,
                "threshold": float(thr),
                "n_test_weeks": n_weeks,
                "event_rate_test": float(y_full.mean()),
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "false_alarms_per_year": fa_py,
                "mean_lead_time_weeks": lead,
            }
        )

    out_df = pd.DataFrame(rows)

    # Pick best threshold under constraints:
    feasible = out_df[
        (out_df["false_alarms_per_year"] <= cfg.max_false_alarms_per_year) &
        (out_df["recall"] >= cfg.min_recall)
    ].copy()

    if len(feasible) > 0:
        # prioritize recall, then precision, then lead time
        feasible = feasible.sort_values(
            ["recall", "precision", "mean_lead_time_weeks"],
            ascending=[False, False, False],
        )
        best = feasible.iloc[0].to_dict()
        best_status = "FOUND"
    else:
        # fallback: maximize F1
        tmp = out_df.sort_values(["f1", "recall", "precision"], ascending=[False, False, False])
        best = tmp.iloc[0].to_dict()
        best_status = "FALLBACK_F1"

    out_path = Path(cfg.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    pd.set_option("display.width", 180)
    pd.set_option("display.max_columns", 50)

    print("=== Threshold sweep (walk-forward) ===")
    print(f"[OK] Dataset: {cfg.dataset_path}")
    print(f"[OK] Target: {cfg.target}")
    print(f"[OK] Saved: {out_path}")
    print("")
    print(f"[INFO] Constraint: false_alarms_per_year <= {cfg.max_false_alarms_per_year}, recall >= {cfg.min_recall}")
    print(f"[INFO] Best threshold status: {best_status}")
    print("---- Best ----")
    print(pd.DataFrame([best]).to_string(index=False))
    print("")
    print("---- Top 10 by F1 ----")
    print(out_df.sort_values(["f1", "recall", "precision"], ascending=[False, False, False]).head(10).to_string(index=False))


if __name__ == "__main__":
    main()