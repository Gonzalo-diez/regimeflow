import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_recall_fscore_support,
)


def load_df(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "date" not in df.columns:
        raise KeyError("Dataset must contain 'date' column (weekly).")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def infer_feature_cols(df: pd.DataFrame, target: str) -> list[str]:
    exclude = {"date", "year"}
    exclude.update([c for c in df.columns if c.startswith("stress_dd_")])
    exclude.add(target)

    cols = []
    for c in df.columns:
        if c in exclude:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)

    if not cols:
        raise ValueError("No numeric feature columns found.")
    return cols


def build_model() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                solver="liblinear",
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            )),
        ]
    )


def safe_roc_auc(y_true: np.ndarray, proba: np.ndarray):
    # ROC-AUC requiere ambas clases
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, proba))


def safe_pr_auc(y_true: np.ndarray, proba: np.ndarray):
    # PR-AUC (average precision) también puede degenerar si no hay positivos
    if y_true.sum() == 0:
        return None
    return float(average_precision_score(y_true, proba))


def choose_threshold_by_recall(y_true: np.ndarray, proba: np.ndarray, recall_target: float) -> float:
    """
    Elige el threshold mínimo que logra recall >= recall_target.
    Si no se puede lograr (p.ej. no hay positivos), devuelve 0.5.
    """
    if y_true.sum() == 0:
        return 0.5

    # ordenamos por proba descendente
    order = np.argsort(-proba)
    y_sorted = y_true[order]
    p_sorted = proba[order]

    # Barrido de umbrales por valores únicos de proba
    uniq = np.unique(p_sorted)
    # Para recall alto suele ser threshold bajo. probamos de alto->bajo.
    for thr in uniq[::-1]:
        yhat = (proba >= thr).astype(int)
        tp = ((yhat == 1) & (y_true == 1)).sum()
        fn = ((yhat == 0) & (y_true == 1)).sum()
        rec = tp / max(1, (tp + fn))
        if rec >= recall_target:
            return float(thr)

    # si no lo logra, usar mínimo para maximizar recall
    return float(uniq.min())


def main(
    dataset: str,
    out_pred_oos: str,
    out_pred_full: str,
    out_metrics: str,
    target: str,
    recall_target: float,
    min_train_rows: int,
    min_test_rows: int,
):
    df = load_df(dataset)

    if target not in df.columns:
        available = [c for c in df.columns if c.startswith("stress_dd_")]
        raise KeyError(f"Target '{target}' not found. Available: {available}")

    # trabajamos solo donde hay target (se cae el tail)
    work = df.dropna(subset=[target]).copy()
    work["year"] = work["date"].dt.year

    feature_cols = infer_feature_cols(work, target)

    years = sorted(work["year"].unique())
    if len(years) < 6:
        raise ValueError("Not enough yearly history for walk-forward evaluation.")

    # Expanding window: train <= Y, test == Y+1
    oos_rows = []
    split_rows = []

    for y in years[:-1]:
        train = work[work["year"] <= y]
        test = work[work["year"] == y + 1]

        if len(train) < min_train_rows or len(test) < min_test_rows:
            continue

        Xtr = train[feature_cols].to_numpy()
        ytr = train[target].astype(int).to_numpy()

        Xte = test[feature_cols].to_numpy()
        yte = test[target].astype(int).to_numpy()

        model = build_model()
        model.fit(Xtr, ytr)

        p_tr = model.predict_proba(Xtr)[:, 1]
        p_te = model.predict_proba(Xte)[:, 1]

        # threshold calibrado SOLO con train del split (sin mirar test)
        thr = choose_threshold_by_recall(ytr, p_tr, recall_target=recall_target)

        yhat_te = (p_te >= thr).astype(int)

        roc = safe_roc_auc(yte, p_te)
        pr = safe_pr_auc(yte, p_te)
        brier = float(brier_score_loss(yte, p_te)) if len(np.unique(yte)) > 1 else None

        prec, rec, f1, _ = precision_recall_fscore_support(
            yte, yhat_te, average="binary", zero_division=0
        )

        split_rows.append({
            "train_through_year": int(y),
            "test_year": int(y + 1),
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "event_rate_test": float(yte.mean()),
            "roc_auc": roc,
            "pr_auc": pr,
            "brier": brier,
            "threshold_by_recall": float(thr),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
        })

        # guardamos OOS por fecha (esto es lo que importa para backtest)
        for d, p in zip(test["date"].to_numpy(), p_te):
            oos_rows.append({"date": pd.to_datetime(d), "proba_stress_oos": float(p)})

    if not split_rows:
        raise RuntimeError("No valid walk-forward splits produced. Check min_train/min_test or data history.")

    oos = pd.DataFrame(oos_rows).sort_values("date").reset_index(drop=True)

    # Proba FULL (in-sample) entrenando con todo el histórico con target.
    # Útil para diagnóstico, pero NO usar para performance.
    model_full = build_model()
    model_full.fit(work[feature_cols].to_numpy(), work[target].astype(int).to_numpy())
    proba_full = model_full.predict_proba(df[feature_cols].to_numpy())[:, 1] if set(feature_cols).issubset(df.columns) else None

    full_pred = pd.DataFrame({"date": df["date"]})
    if proba_full is not None:
        full_pred["proba_stress_full_fit"] = proba_full

    # métricas agregadas (solo sobre splits válidos)
    valid_roc = [x["roc_auc"] for x in split_rows if x["roc_auc"] is not None]
    valid_pr = [x["pr_auc"] for x in split_rows if x["pr_auc"] is not None]
    valid_brier = [x["brier"] for x in split_rows if x["brier"] is not None]

    metrics = {
        "dataset": dataset,
        "target": target,
        "n_rows_total": int(len(df)),
        "n_rows_with_target": int(len(work)),
        "features": feature_cols,
        "recall_target_for_threshold": float(recall_target),
        "walk_forward": split_rows,
        "summary": {
            "splits_total": int(len(split_rows)),
            "avg_roc_auc": float(np.mean(valid_roc)) if valid_roc else None,
            "avg_pr_auc": float(np.mean(valid_pr)) if valid_pr else None,
            "avg_brier": float(np.mean(valid_brier)) if valid_brier else None,
            "avg_precision": float(np.mean([x["precision"] for x in split_rows])),
            "avg_recall": float(np.mean([x["recall"] for x in split_rows])),
        },
    }

    Path(out_pred_oos).parent.mkdir(parents=True, exist_ok=True)
    Path(out_pred_full).parent.mkdir(parents=True, exist_ok=True)
    Path(out_metrics).parent.mkdir(parents=True, exist_ok=True)

    oos.to_parquet(out_pred_oos, index=False)
    full_pred.to_parquet(out_pred_full, index=False)

    with open(out_metrics, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # print resumen + último oos
    last_oos = oos.iloc[-1] if len(oos) else None

    print("=== Market Stress Forecast (v6 - honest) ===")
    print(f"[OK] Dataset: {dataset}")
    print(f"[OK] Target:  {target}")
    print(f"[OK] Saved OOS pred:  {out_pred_oos}")
    print(f"[OK] Saved FULL pred: {out_pred_full}")
    print(f"[OK] Saved metrics:   {out_metrics}")
    print("")
    print("---- Summary ----")
    s = metrics["summary"]
    print(f"splits: {s['splits_total']}")
    print(f"avg_roc_auc: {s['avg_roc_auc']}")
    print(f"avg_pr_auc:  {s['avg_pr_auc']}")
    print(f"avg_brier:   {s['avg_brier']}")
    print(f"avg_precision: {s['avg_precision']:.4f}")
    print(f"avg_recall:    {s['avg_recall']:.4f}")

    if last_oos is not None:
        print("")
        print("---- Latest OOS ----")
        print(f"date:  {pd.to_datetime(last_oos['date']).date().isoformat()}")
        print(f"proba: {float(last_oos['proba_stress_oos']):.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, help="Parquet dataset (weekly) with targets")
    p.add_argument("--out-pred-oos", required=True, help="Parquet output with out-of-sample probs")
    p.add_argument("--out-pred-full", required=True, help="Parquet output with full-fit probs (diagnostic)")
    p.add_argument("--out-metrics", required=True, help="JSON output with walk-forward metrics")
    p.add_argument("--target", default="stress_dd_10_12w", help="e.g. stress_dd_10_12w or stress_dd_10_4w")
    p.add_argument("--recall-target", type=float, default=0.80, help="Threshold chosen to achieve this recall on TRAIN per split")
    p.add_argument("--min-train-rows", type=int, default=200)
    p.add_argument("--min-test-rows", type=int, default=30)
    args = p.parse_args()

    main(
        dataset=args.dataset,
        out_pred_oos=args.out_pred_oos,
        out_pred_full=args.out_pred_full,
        out_metrics=args.out_metrics,
        target=args.target,
        recall_target=args.recall_target,
        min_train_rows=args.min_train_rows,
        min_test_rows=args.min_test_rows,
    )
