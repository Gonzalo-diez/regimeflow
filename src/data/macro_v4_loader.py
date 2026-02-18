from pathlib import Path
import pandas as pd
from src.config.config import RAW_DIR

EXTRA_DIR = RAW_DIR / "macro_extra_v4"

def load_base_daily():
    return pd.read_parquet(RAW_DIR / "macro_with_sp500_daily.parquet")

def load_extra_daily():
    dfs = []
    for file in EXTRA_DIR.glob("*.csv"):
        df = pd.read_csv(file, parse_dates=["date"])
        df = df.set_index("date").sort_index()
        dfs.append(df)
    if not dfs:
        return None
    return pd.concat(dfs, axis=1).sort_index()

def build_macro_daily_v4():
    base = load_base_daily()
    extra = load_extra_daily()
    if extra is not None:
        # Alinear índices por outer join y forward-fill
        df = base.join(extra, how="outer").sort_index()
    else:
        df = base
    df = df.ffill()
    return df