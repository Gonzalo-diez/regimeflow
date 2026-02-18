import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_data(dataset_path: str) -> pd.DataFrame:
    df = pd.read_parquet(dataset_path)
    if "date" not in df.columns:
        raise KeyError("Dataset must contain 'date' column.")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def infer_feature_cols(df: pd.DataFrame) -> list[str]:
    # Excluye date y TODOS los targets stress_dd_*
    exclude = {"date"}
    exclude.update([c for c in df.columns if c.startswith("stress_dd_")])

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
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("clf", LogisticRegression(
                solver="liblinear",
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            )),
        ]
    )


def main(dataset_path: str, output_path: str, target: str, threshold: float):
    df = load_data(dataset_path)

    if target not in df.columns:
        available = [c for c in df.columns if c.startswith("stress_dd_")]
        raise KeyError(f"Target '{target}' not found. Available: {available}")

    feature_cols = infer_feature_cols(df)

    # Entrenamos solo donde el target existe (no NaN)
    train_df = df.dropna(subset=[target]).copy()
    if len(train_df) < 200:
        raise ValueError(f"Too few training rows after dropping NaN target: {len(train_df)}")

    X_train = train_df[feature_cols].to_numpy()
    y_train = pd.to_numeric(train_df[target], errors="coerce").astype(int).to_numpy()

    # Fit
    model = build_model()
    model.fit(X_train, y_train)

    # Forecast: prob para TODAS las filas (incluye la última semana)
    X_all = df[feature_cols].to_numpy()
    proba_all = model.predict_proba(X_all)[:, 1]
    signal_all = (proba_all >= float(threshold)).astype(int)

    out = pd.DataFrame({
        "date": df["date"],
        "target": target,
        "proba_stress": proba_all,
        "signal": signal_all,
        "threshold": float(threshold),
    })

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    last = out.iloc[-1]
    print("=== Market Stress Forecast (LogReg) ===")
    print(f"[OK] Dataset: {dataset_path}")
    print(f"[OK] Target:  {target}")
    print(f"[OK] Saved:   {out_path}")
    print("")
    print("---- Latest ----")
    print(f"date:        {last['date'].date().isoformat()}")
    print(f"proba:       {last['proba_stress']:.4f}")
    print(f"threshold:   {float(threshold):.2f}")
    print(f"signal:      {int(last['signal'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LogReg on market stress target and output weekly stress forecast.")
    parser.add_argument("--dataset", type=str, required=True, help="Parquet dataset path.")
    parser.add_argument("--output", type=str, required=True, help="CSV output path.")
    parser.add_argument("--target", type=str, default="stress_dd_7_12w", help="Target column (e.g., stress_dd_7_12w).")
    parser.add_argument("--threshold", type=float, default=0.67, help="Decision threshold for signal.")

    args = parser.parse_args()
    main(args.dataset, args.output, args.target, args.threshold)
