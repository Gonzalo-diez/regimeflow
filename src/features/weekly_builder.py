# src/features/weekly_builder.py
import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.data.io import save_processed, save_features
from src.config.config import RAW_DIR, PROCESSED_DIR, FEATURES_DIR


os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(FEATURES_DIR, exist_ok=True)


def load_daily_dataset() -> pd.DataFrame:
    path = RAW_DIR / "macro_with_sp500_daily.parquet"
    return pd.read_parquet(path)


def build_weekly_features():
    df_daily = load_daily_dataset()

    # semanal (viernes)
    weekly = df_daily.resample("W-FRI").last()

    # retornos y volatilidad del S&P
    weekly["sp500_ret_1w"] = weekly["sp500"].pct_change(1)
    weekly["sp500_ret_4w"] = weekly["sp500"].pct_change(4)
    weekly["sp500_rolling_vol_12w"] = weekly["sp500_ret_1w"].rolling(12).std()

    # curva de tasas
    if {"yield_10y", "yield_2y"}.issubset(weekly.columns):
        weekly["yield_curve_10y_2y"] = weekly["yield_10y"] - weekly["yield_2y"]

    # cambios 4 semanas
    for col in ["fed_funds", "balance_sheet", "m2", "unemployment", "vix"]:
        if col in weekly.columns:
            weekly[f"{col}_chg_4w"] = weekly[col].diff(4)

    weekly = weekly.dropna()

    save_processed(weekly, "macro_weekly_base")

    # features para modelo (sin columna sp500)
    feature_cols = [c for c in weekly.columns if c != "sp500"]
    X = weekly[feature_cols].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    features = pd.DataFrame(X_scaled, index=X.index, columns=feature_cols)

    save_features(features, "weekly_macro_features")

    return weekly, features, scaler