import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    classification_report,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib


DATA_PATH = Path("outputs/macro_cycle_features_dataset.parquet")
MODELS_DIR = Path("models/v5")
TEST_SIZE_FRACTION = 0.2  # último 20% como test temporal


def load_data() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH)

    if "date" not in df.columns:
        raise KeyError("No encuentro columna 'date' en el dataset de features.")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def train_and_evaluate(df: pd.DataFrame, target_col: str):
    """
    Entrena un modelo de regresión logística para el target dado (bull_6m o crisis_6m)
    y devuelve el pipeline entrenado + métricas.
    """
    if target_col not in df.columns:
        raise KeyError(f"No encuentro '{target_col}' en el dataset.")

    # Definir features: todo menos estas columnas
    excluded = {
        "date",
        "cycle_phase",
        "ret_6m_fwd",
        "max_dd_6m_fwd",
        "bull_6m",
        "crisis_6m",
    }
    feature_cols = [c for c in df.columns if c not in excluded]

    # Filtramos filas sin el target
    df_use = df.dropna(subset=[target_col]).copy()
    X = df_use[feature_cols].to_numpy()
    y = df_use[target_col].to_numpy().astype(int)

    # Split temporal: último TEST_SIZE_FRACTION para test
    n = len(df_use)
    split_idx = int(n * (1.0 - TEST_SIZE_FRACTION))

    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    print(f"\n=== Entrenando modelo para target: {target_col} ===")
    print(f"Total muestras: {n}, train: {len(y_train)}, test: {len(y_test)}")
    print("Distribución train (clases):", np.bincount(y_train))
    print("Distribución test  (clases):", np.bincount(y_test))

    # Pipeline: escalado + logística
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=500,
                    solver="lbfgs",
                ),
            ),
        ]
    )

    pipe.fit(X_train, y_train)

    # Probabilidades y métricas
    y_proba = pipe.predict_proba(X_test)[:, 1]
    y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    try:
        auc = roc_auc_score(y_test, y_proba)
    except ValueError:
        auc = np.nan

    brier = brier_score_loss(y_test, y_proba)
    baseline = y_test.mean()  # proporción de clase 1 en test

    print(f"Accuracy:       {acc:.3f}")
    print(f"AUC:            {auc:.3f}")
    print(f"Brier score:    {brier:.3f}")
    print(f"Tasa clase=1:   {baseline:.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, digits=3))

    return pipe, feature_cols


def main():
    df = load_data()

    # Entrenamos SOLO el modelo de vulnerabilidad 6m
    vuln_model, vuln_features = train_and_evaluate(df, target_col="vulnerabilidad_6m")

    # Guardamos bundle: modelo + lista de features
    bundle = {
        "model": vuln_model,
        "features": vuln_features,
    }

    OUTPUT_DIR = Path("models/v5")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "vulnerabilidad_6m_logreg.joblib"

    joblib.dump(bundle, out_path)
    print(f"\nGuardado modelo vulnerabilidad_6m en: {out_path}")


if __name__ == "__main__":
    main()