# src/data/downloader.py
import os
from pathlib import Path
from src.data.io import save_raw
import pandas as pd
import yfinance as yf
from fredapi import Fred

from src.config.config import (
    START_DATE, END_DATE,
    RAW_DIR,
    FRED_API_KEY, FRED_SERIES,
    SP500_TICKER,
)

# Aseguramos carpetas
os.makedirs(RAW_DIR, exist_ok=True)


def get_fred_client() -> Fred:
    if not FRED_API_KEY or FRED_API_KEY == "PONE_TU_API_KEY_ACÁ":
        raise ValueError("Configura FRED_API_KEY en src/config/config.py")
    return Fred(api_key=FRED_API_KEY)


def download_sp500() -> pd.DataFrame:
    # NO usamos group_by, dejamos el default y manejamos ambos casos
    df = yf.download(
        SP500_TICKER,
        start=START_DATE,
        end=END_DATE,
        progress=False,
        auto_adjust=False,   # para que exista Adj Close
    )

    if df.empty:
        raise RuntimeError("No se descargaron datos del S&P500")

    # Caso 1: columnas simples (Open, High, Low, Close, Adj Close, Volume)
    if not isinstance(df.columns, pd.MultiIndex):
        if "Adj Close" in df.columns:
            col = "Adj Close"
        elif "Close" in df.columns:
            col = "Close"
        else:
            raise KeyError(f"No se encontró 'Adj Close' ni 'Close' en columnas simples: {df.columns}")

        df = df[[col]].rename(columns={col: "sp500"})

    # Caso 2: columnas MultiIndex (nivel 0: OHLC, nivel 1: ticker)
    else:
        level0 = df.columns.get_level_values(0)

        if "Adj Close" in level0:
            # xs selecciona por nivel del MultiIndex
            df_sel = df.xs("Adj Close", axis=1, level=0)
        elif "Close" in level0:
            df_sel = df.xs("Close", axis=1, level=0)
        else:
            raise KeyError(
                f"No se encontró 'Adj Close' ni 'Close' en MultiIndex columns: {df.columns}"
            )

        # df_sel ahora tiene como columnas los tickers (para un ticker, una sola col)
        if isinstance(df_sel, pd.Series):
            df = df_sel.to_frame(name="sp500")
        else:
            # un solo ticker => una columna
            df_sel.columns = ["sp500"]
            df = df_sel

    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    path = RAW_DIR / "sp500_raw.parquet"
    df.to_parquet(path)
    print(f"[OK] S&P500 guardado en {path}")
    return df

def download_macro_series() -> pd.DataFrame:
    fred = get_fred_client()
    series = {}

    for name, series_id in FRED_SERIES.items():
        print(f"[INFO] Descargando {name} ({series_id})...")
        try:
            s = fred.get_series(series_id, observation_start=START_DATE, observation_end=END_DATE)
        except Exception as e:
            print(f"[ERROR] Falló la serie {name} ({series_id}): {e}")
            # Re-lanzamos para cortar la ejecución y ver exactamente cuál es
            raise
        series[name] = s

    df = pd.DataFrame(series)
    df.index.name = "date"
    return df


def build_raw_dataset() -> pd.DataFrame:
    """Descarga S&P + macro y genera un solo DF diario alineado."""
    sp = download_sp500()
    macro = download_macro_series()

    df = sp.join(macro, how="outer").sort_index().ffill()
    path = RAW_DIR / "macro_with_sp500_daily.parquet"
    df.to_parquet(path)
    print(f"[OK] Dataset combinado guardado en {path}")
    return df