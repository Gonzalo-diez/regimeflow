# scripts/add_cycle_phase_v4.py

import pandas as pd
from pathlib import Path

INPUT_PATH = Path("outputs/macro_weekly_v4_hmm.parquet")
OUTPUT_PATH = Path("outputs/macro_weekly_v4_with_cycle.parquet")

# ⬇⬇⬇ ACA VA EL MAPPING ⬇⬇⬇
REGIME_TO_PHASE = {
    1: "expansion_estable",        # retorno +, vol baja/media, DD razonable
    2: "expansion_fuerte",         # retorno ++, vol baja, DD bajo
    4: "late_cycle_volatil",       # retorno ++, vol alta
    5: "desaceleracion",           # retorno + chico / neutro, vol media
    7: "fragilidad_pre_crisis",    # retornos no tan malos pero DD gordo
    3: "crisis_aguda",             # retornos muy negativos, vol altísima
    6: "recesion_stress",          # retornos -, DD grande, vol media/alta
    0: "transicion_rango",         # retorno ~0, zona intermedia/mixta
}

def main():
    df = pd.read_parquet(INPUT_PATH)

    # Aseguramos columna date
    if "date" not in df.columns and isinstance(df.index, (pd.DatetimeIndex, pd.PeriodIndex)):
        df = df.copy()
        df["date"] = pd.to_datetime(df.index)

    # Creamos retornos si no existen
    if "sp500" not in df.columns:
        raise KeyError(f"No encuentro 'sp500' en columnas: {df.columns}")

    # Retorno semanal histórico
    df["ret_1w"] = df["sp500"].pct_change()

    # Retorno semanal forward (para targets de 6m)
    df["ret_1w_fwd"] = df["ret_1w"].shift(-1)

    if "regime_hmm_v4" not in df.columns:
        raise KeyError(f"No encuentro 'regime_hmm_v4' en columnas: {df.columns}")

    df["cycle_phase"] = df["regime_hmm_v4"].map(REGIME_TO_PHASE).fillna("desconocido")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH)

if __name__ == "__main__":
    main()