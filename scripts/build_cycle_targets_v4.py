import pandas as pd
import numpy as np

INPUT_PATH = "outputs/macro_weekly_v4_with_cycle.parquet"
OUTPUT_PATH = "outputs/macro_cycle_ml_dataset.parquet"

def main():
    df = pd.read_parquet(INPUT_PATH).copy()

    # 1) Regímenes considerados vulnerables
    vulnerable_states = [
        "fragilidad_pre_crisis",
        "recesion_stress",
        "crisis_aguda",
        "late_cycle_volatil"
    ]
    df["is_vulnerable_regime"] = df["cycle_phase"].isin(vulnerable_states)

    # 2) Condiciones cuantitativas de estrés macro
    df["yc_inversion"] = df["yc_10y_3m"] < 0
    df["credit_widening"] = df["credit_spread"] > df["credit_spread"].rolling(52).mean()
    df["inflation_pressure"] = df["cpi_yoy"] > df["cpi_yoy"].rolling(12).mean()
    df["unemp_deterioration"] = df["unemployment"] > df["unemployment"].rolling(26).mean()

    # 3) Señal combinada de vulnerabilidad actual
    df["vulnerabilidad"] = (
        df["is_vulnerable_regime"] |
        df["yc_inversion"] |
        df["credit_widening"] |
        df["inflation_pressure"] |
        df["unemp_deterioration"]
    ).astype(int)

    # 4) Target futuro a 6 meses
    df["vulnerabilidad_6m"] = df["vulnerabilidad"].shift(-26)
    df["vulnerabilidad_6m"] = df["vulnerabilidad_6m"].fillna(0)

    # 5) Guardar dataset final
    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"Listo. Guardado dataset ML en: {OUTPUT_PATH}")

    print("Distribución vulnerabilidad_6m:")
    print(df["vulnerabilidad_6m"].value_counts())

if __name__ == "__main__":
    main()