import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.data.io import save_processed, save_features
from src.config.config import PROCESSED_DIR, FEATURES_DIR
from src.data.macro_v4_loader import build_macro_daily_v4

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(FEATURES_DIR, exist_ok=True)


def build_weekly_v4():
    # 1) dataset diario base + extras
    daily = build_macro_daily_v4()

    # 2) resample a viernes semanal
    weekly = daily.resample("W-FRI").last()
    
    if not isinstance(weekly, pd.DataFrame):
        raise TypeError(f"Expected weekly DataFrame, got {type(weekly)}")

    if weekly.empty:
        raise ValueError("weekly is empty after build_weekly_v4(); check dropna(how='any') in weekly_builder_v4.py")
    
    # === NUEVAS FEATURES MACRO DERIVADAS ===

    # Curva de tasas: spreads 10Y-2Y y 10Y-3M
    if {"yield_10y", "yield_2y"}.issubset(daily.columns):
        weekly["yc_10y_2y"] = weekly["yield_10y"] - weekly["yield_2y"]

    if {"yield_10y", "yield_3m"}.issubset(daily.columns):
        weekly["yc_10y_3m"] = weekly["yield_10y"] - weekly["yield_3m"]

    # Inflación: CPI YoY a partir de CPI nivel (mensual)
    if "cpi" in daily.columns:
        # Pasamos a mensual y calculamos YoY
        monthly_cpi = daily["cpi"].resample("ME").last()
        cpi_yoy_monthly = monthly_cpi.pct_change(12)
        # Re-muestreo a semanal con forward-fill
        weekly["cpi_yoy"] = (
            cpi_yoy_monthly
            .resample("W-FRI")
            .last()
            .ffill()
        )

    # Crédito / spreads
    if "baa_spread" in weekly.columns:
        weekly["credit_spread"] = weekly["baa_spread"]

    if {"hy_oas", "ig_oas"}.issubset(weekly.columns):
        weekly["hy_ig_spread"] = weekly["hy_oas"] - weekly["ig_oas"]

    # 3) volatilidad realizada del SP500 (si existe la columna 'sp500')
    if "sp500" in daily.columns:
        ret_d = daily["sp500"].pct_change()
        realized_4w = ret_d.rolling(20).std() * (252 ** 0.5)
        realized_12w = ret_d.rolling(60).std() * (252 ** 0.5)

        weekly["realized_vol_4w"] = realized_4w.resample("W-FRI").last()
        weekly["realized_vol_12w"] = realized_12w.resample("W-FRI").last()

    # 4) cambios 4w y 12w para todas las columnas numéricas (sobre weekly ya con realized_vol)
    num_cols = weekly.select_dtypes(include="number").columns
    for col in num_cols:
        weekly[f"{col}_chg_4w"] = weekly[col].pct_change(4)
        weekly[f"{col}_chg_12w"] = weekly[col].pct_change(12)

    # 5) z-scores 52w para todas las columnas numéricas (incluyendo las nuevas)
    num_cols_all = weekly.select_dtypes(include="number").columns
    for col in num_cols_all:
        roll = weekly[col].rolling(52)
        weekly[f"{col}_z_52w"] = (weekly[col] - roll.mean()) / roll.std()

    # --- SANITIZACIÓN DE FEATURES ---
    # Reemplazar inf y -inf por NaN
    weekly = weekly.replace([np.inf, -np.inf], np.nan)

    # Quitar filas con NaN
    core_cols = [
        "sp500",
        "realized_vol_4w",
        "realized_vol_12w",
        "yc_10y_2y",
        "yc_10y_3m",
    ]

    weekly = weekly.dropna(subset=[c for c in core_cols if c in weekly.columns])

    # (Opcional) recortar valores extremos para evitar outliers absurdos
    weekly = weekly.clip(lower=-1e6, upper=1e6)

    # 6) guardar base
    save_processed(weekly, "macro_weekly_v4_base")
    
    weekly = weekly.copy()

    # 7) features escaladas (sin columna sp500 como "target")
    feature_cols = [c for c in weekly.columns if c != "sp500"]
    X = weekly[feature_cols].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    features = pd.DataFrame(X_scaled, index=X.index, columns=feature_cols)

    save_features(features, "weekly_macro_features_v4")

    return weekly, features, scaler
