import numpy as np
import pandas as pd
from pathlib import Path

INPUT_PATH = Path("outputs/macro_cycle_ml_dataset.parquet")
OUTPUT_PATH = Path("outputs/macro_cycle_features_dataset.parquet")

# Nombre de la columna de retorno semanal FORWARD que ya existe
RET_FWD_COL = "ret_1w_fwd"   # esta SÍ está en tu dataset


# Variables macro que queremos (si existen, las usamos; si no, se ignoran)
MACRO_COL_CANDIDATES = [
    "pmi_manu",
    "pmi_serv",
    "yc_10y_2y",
    "yc_10y_3m",
    "dxy",
    "credit_spread",
    "cpi_yoy",
]


def compute_recent_drawdown(returns: pd.Series, window: int) -> pd.Series:
    """
    Calcula un drawdown reciente en ventana deslizante.
    Para cada punto t, mira los últimos 'window' retornos y calcula el max drawdown
    de esa subserie (como porcentaje negativo).

    returns: serie de retornos (ej. 0.01 = +1%)
    window: tamaño de la ventana (en semanas)
    """
    def dd_window(x: np.ndarray) -> float:
        curve = np.cumprod(1.0 + x)
        peak = np.maximum.accumulate(curve)
        dd = curve / peak - 1.0
        return dd.min()

    return returns.rolling(window=window, min_periods=window).apply(dd_window, raw=True)


def main():
    df = pd.read_parquet(INPUT_PATH)

    # Aseguramos una columna de fecha para ordenar
    if "date" not in df.columns and isinstance(df.index, (pd.DatetimeIndex, pd.PeriodIndex)):
        df = df.copy()
        df["date"] = pd.to_datetime(df.index)

    if "date" not in df.columns:
        raise KeyError(f"No encuentro columna 'date' ni índice datetime. Columnas: {df.columns}")

    df = df.sort_values("date").reset_index(drop=True)

    # ============================================================
    # 0) Crear retorno semanal HISTÓRICO a partir del forward
    # ============================================================

    if RET_FWD_COL not in df.columns:
        raise KeyError(
            f"No encontré la columna '{RET_FWD_COL}' en el dataset. "
            f"Columnas disponibles: {list(df.columns)}"
        )

    # Retorno histórico: el retorno de la semana pasada
    # Para la semana t, usamos el ret_1w_fwd de t-1
    df["ret_1w"] = df[RET_FWD_COL].shift(1)
    ret_col = "ret_1w"
    print("Creada columna de retorno histórico:", ret_col)

    # ============================================================
    # 1) Features de ciclo y régimen (categóricos)
    # ============================================================

    if "cycle_phase" not in df.columns:
        raise KeyError("No encuentro 'cycle_phase' en el dataset. Corré antes add_cycle_phase_v4.py")

    if "regime_hmm_v4" not in df.columns:
        raise KeyError("No encuentro 'regime_hmm_v4' en el dataset.")

    # One-hot de cycle_phase
    phase_dummies = pd.get_dummies(df["cycle_phase"], prefix="phase", drop_first=False)

    # Régimen como numérico
    df["regime_hmm_v4"] = df["regime_hmm_v4"].astype(int)

    # ============================================================
    # 2) Features de retornos y volatilidad (ventanas)
    # ============================================================

    # Retornos acumulados recientes
    df["ret_4w_sum"] = df[ret_col].rolling(4, min_periods=4).sum()
    df["ret_12w_sum"] = df[ret_col].rolling(12, min_periods=12).sum()

    # Medias de retorno recientes
    df["ret_4w_mean"] = df[ret_col].rolling(4, min_periods=4).mean()
    df["ret_12w_mean"] = df[ret_col].rolling(12, min_periods=12).mean()

    # Volatilidad reciente
    df["vol_4w"] = df[ret_col].rolling(4, min_periods=4).std()
    df["vol_12w"] = df[ret_col].rolling(12, min_periods=12).std()

    # Drawdown reciente en 12 semanas
    df["dd_12w"] = compute_recent_drawdown(df[ret_col].fillna(0.0), window=12)

    # ============================================================
    # 3) Lags simples de algunas variables macro
    # ============================================================

    macro_features_used = []
    for col in MACRO_COL_CANDIDATES:
        if col in df.columns:
            # valor actual y un lag de 4 semanas (~1 mes)
            df[f"{col}_lag0"] = df[col]
            df[f"{col}_lag4"] = df[col].shift(4)
            macro_features_used.extend([f"{col}_lag0", f"{col}_lag4"])

    if macro_features_used:
        print("Variables macro usadas:", macro_features_used)
    else:
        print("Aviso: no se encontró ninguna de las columnas macro candidatas, "
              "solo se usarán features de ciclo y retornos.")

    # ============================================================
    # 4) Preparar dataset final de features
    # ============================================================

    # Targets (los mantenemos)
    target_cols = ["vulnerabilidad_6m", "bull_6m", "crisis_6m", "ret_6m_fwd", "max_dd_6m_fwd"]

    for t in target_cols:
        if t not in df.columns:
            print(f"Aviso: {t} no está en el dataset, se ignorará como target.")

    # Conjunto de columnas base que queremos llevar al dataset resultante
    base_cols = ["date", "regime_hmm_v4", "cycle_phase"]

    # Features numéricas que acabamos de crear
    feature_cols = [
        "ret_4w_sum",
        "ret_12w_sum",
        "ret_4w_mean",
        "ret_12w_mean",
        "vol_4w",
        "vol_12w",
        "dd_12w",
    ]

    # Agregamos variables macro efectivamente usadas
    feature_cols.extend(macro_features_used)

    # Filtramos las filas con suficiente historial (sin NaN en ventanas clave)
    cols_for_nan_filter = ["ret_12w_mean", "vol_12w", "dd_12w"]
    df_features = df.dropna(subset=[c for c in cols_for_nan_filter if c in df.columns]).copy()

    # One-hot al final, alineado con df_features
    phase_dummies_aligned = phase_dummies.loc[df_features.index]
    df_features = pd.concat([df_features, phase_dummies_aligned], axis=1)

    # Armamos el orden de columnas final
    final_cols = (
        base_cols
        + [c for c in df_features.columns if c.startswith("phase_")]  # dummies
        + [c for c in feature_cols if c in df_features.columns]
        + [c for c in target_cols if c in df_features.columns]
    )

    df_final = df_features[final_cols].reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_parquet(OUTPUT_PATH)

    print("Listo. Guardado dataset de features en:", OUTPUT_PATH)
    print("Shape final:", df_final.shape)
    print("Columnas finales:")
    print(df_final.columns.tolist())


if __name__ == "__main__":
    main()