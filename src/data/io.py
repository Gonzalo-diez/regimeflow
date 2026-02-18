# src/data/io.py
from pathlib import Path
import os
import pandas as pd

from src.config.config import (
    RAW_DIR,
    PROCESSED_DIR,
    FEATURES_DIR,
    OUTPUTS_DIR,
)

# Aseguramos que existan
for d in [RAW_DIR, PROCESSED_DIR, FEATURES_DIR, OUTPUTS_DIR]:
    os.makedirs(d, exist_ok=True)


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    """Guarda un DataFrame en parquet (crea la carpeta si no existe)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)


def load_parquet(path: Path) -> pd.DataFrame:
    """Carga un parquet y tira error claro si no existe."""
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo: {path}")
    return pd.read_parquet(path)


# ----- Helpers por tipo de dato -----

def save_raw(df: pd.DataFrame, name: str) -> Path:
    path = RAW_DIR / f"{name}.parquet"
    save_parquet(df, path)
    return path


def load_raw(name: str) -> pd.DataFrame:
    path = RAW_DIR / f"{name}.parquet"
    return load_parquet(path)


def save_processed(df: pd.DataFrame, name: str) -> Path:
    path = PROCESSED_DIR / f"{name}.parquet"
    save_parquet(df, path)
    return path


def load_processed(name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{name}.parquet"
    return load_parquet(path)

def load_processed_data(file_path: str) -> pd.DataFrame:
    """Carga datos procesados desde un archivo CSV o Parquet"""
    if file_path.endswith('.csv'):
        return pd.read_csv(file_path)
    elif file_path.endswith('.parquet'):
        return pd.read_parquet(file_path)
    else:
        raise ValueError(f"Unsupported file format for {file_path}")


def save_features(df: pd.DataFrame, name: str) -> Path:
    path = FEATURES_DIR / f"{name}.parquet"
    save_parquet(df, path)
    return path


def load_features(name: str) -> pd.DataFrame:
    path = FEATURES_DIR / f"{name}.parquet"
    return load_parquet(path)


def save_output(df: pd.DataFrame, name: str) -> Path:
    path = OUTPUTS_DIR / f"{name}.parquet"
    save_parquet(df, path)
    return path


def load_output(name: str) -> pd.DataFrame:
    path = OUTPUTS_DIR / f"{name}.parquet"
    return load_parquet(path)