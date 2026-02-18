import pandas as pd
import joblib
from pathlib import Path

FEATURES_PATH = Path("outputs/macro_cycle_features_dataset.parquet")
MODELS_DIR = Path("models/v5")
OUTPUT_PATH = Path("outputs/cycle_report_latest.md")


def load_latest_row():
    df = pd.read_parquet(FEATURES_PATH)

    if "date" not in df.columns:
        raise KeyError(f"No encuentro columna 'date' en el dataset. Columnas: {df.columns}")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Última semana como DataFrame (no Series)
    latest = df.iloc[[-1]]
    return latest


def load_model_bundle(target_name: str):
    """
    Carga el joblib y devuelve (model, features).
    El joblib está guardado como {"model": pipe, "features": feature_cols}.
    """
    path = MODELS_DIR / f"{target_name}_logreg.joblib"
    bundle = joblib.load(path)

    # Si algún día guardaste solo el modelo, fallback
    if not isinstance(bundle, dict):
        raise ValueError(f"El archivo {path} no es un dict con 'model' y 'features'.")

    model = bundle.get("model")
    features = bundle.get("features")

    if model is None or features is None:
        raise ValueError(f"El archivo {path} no contiene 'model' y 'features' como se esperaba.")

    return model, features


def main():
    latest = load_latest_row()

    current_date = latest["date"].iloc[0]
    current_phase = latest["cycle_phase"].iloc[0]
    current_regime = latest["regime_hmm_v4"].iloc[0]

    # Cargamos modelo de vulnerabilidad 6m
    vuln_model, vuln_features = load_model_bundle("vulnerabilidad_6m")

    X_vuln = latest[vuln_features].to_numpy()
    vuln_prob = float(vuln_model.predict_proba(X_vuln)[0, 1])

    md = []
    md.append(f"# RegimeFlow v4 – Reporte de ciclo\n")
    md.append(f"- Fecha última observación: **{current_date.date()}**")
    md.append(f"- Fase de ciclo: **{current_phase}**")
    md.append(f"- Régimen HMM v4: **{current_regime}**\n")

    md.append("## Riesgo de vulnerabilidad a 6 meses\n")
    md.append(f"- Probabilidad estimada de **vulnerabilidad_6m = 1**: **{vuln_prob:.3f}**\n")

    # Interpretación rápida
    if vuln_prob < 0.25:
        nivel = "bajo"
    elif vuln_prob < 0.5:
        nivel = "moderado"
    elif vuln_prob < 0.75:
        nivel = "alto"
    else:
        nivel = "muy alto"

    md.append(f"- Nivel de riesgo cualitativo: **{nivel.upper()}**\n")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(md), encoding="utf-8")

    print(f"✅ Reporte de ciclo generado en: {OUTPUT_PATH}")
    print(f"Prob vulnerabilidad_6m: {vuln_prob:6.3f}")


if __name__ == "__main__":
    main()