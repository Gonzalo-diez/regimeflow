import pandas as pd
from pathlib import Path

ROLL_Z = 52
MIN_PERIODS = 26

ALIASES = {
    "fed_bs": ["WALCL", "walcl", "balance_sheet", "fed_balance_sheet", "fed_bs", "balanceSheet", "balancesheet"],
    "tga": ["WTREGEN", "tga", "treasury_general_account"],
    "rrp": ["RRPONTSYD", "rrp", "on_rrp", "rrp_overnight"],
}

def zscore(series: pd.Series, window: int = ROLL_Z) -> pd.Series:
    roll = series.rolling(window=window, min_periods=MIN_PERIODS)
    return (series - roll.mean()) / roll.std()

def _normalize_date_index(df: pd.DataFrame) -> pd.DataFrame:
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date").sort_index()
    if isinstance(df.index, pd.DatetimeIndex):
        return df.sort_index()
    raise ValueError("Macro parquet must have 'date' column or DatetimeIndex.")

def _pick_col_optional(df: pd.DataFrame, keys: list[str]) -> str | None:
    cols = set(df.columns)
    for k in keys:
        if k in cols:
            return k
    return None

def load_weekly_series_optional(macro_path: str, col_aliases: list[str]) -> pd.Series | None:
    df = pd.read_parquet(macro_path)
    df = _normalize_date_index(df)

    col = _pick_col_optional(df, col_aliases)
    if col is None:
        return None

    s = df[col].astype(float)
    s = s.resample("W-FRI").last().dropna()
    return s

def build_market_ml_dataset_v2(
    base_weekly_path: str,
    macro_path: str,
    out_path: str,
):
    base = pd.read_parquet(base_weekly_path)
    if "date" not in base.columns:
        raise KeyError("Base weekly dataset must contain 'date' column.")
    base["date"] = pd.to_datetime(base["date"])
    base = base.sort_values("date").set_index("date")

    fed_bs = load_weekly_series_optional(macro_path, ALIASES["fed_bs"])
    rrp = load_weekly_series_optional(macro_path, ALIASES["rrp"])
    tga = load_weekly_series_optional(macro_path, ALIASES["tga"])  # puede faltar

    if fed_bs is None:
        raise KeyError("No balance sheet series found in macro_raw.parquet (expected something like 'balance_sheet').")
    if rrp is None:
        raise KeyError("No RRP series found in macro_raw.parquet (expected something like 'rrp').")

    base["fed_balance_z"] = zscore(fed_bs).reindex(base.index)
    base["rrp_z"] = zscore(rrp).reindex(base.index)

    if tga is not None:
        base["tga_z"] = zscore(tga).reindex(base.index)
        tga_status = "OK"
    else:
        base["tga_z"] = pd.NA
        tga_status = "MISSING (filled NA)"

    base = base.reset_index()

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    base.to_parquet(out_path, index=False)

    print("=== Build Market ML Dataset v2 ===")
    print(f"[OK] Base:   {base_weekly_path}")
    print(f"[OK] Macro:  {macro_path}")
    print(f"[OK] Saved:  {out_path}")
    print(f"[INFO] Rows: {len(base)} | Cols: {len(base.columns)}")
    print("[INFO] Added: fed_balance_z (OK), rrp_z (OK), tga_z (" + tga_status + ")")
