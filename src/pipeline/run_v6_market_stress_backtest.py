import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def max_drawdown(returns: pd.Series) -> float:
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    dd = (cum / peak) - 1
    return float(dd.min())


def sharpe(returns: pd.Series, freq: int = 52) -> float:
    s = returns.std()
    if s == 0 or np.isnan(s):
        return 0.0
    return float((returns.mean() / s) * np.sqrt(freq))


def infer_date_col(df: pd.DataFrame):
    for c in ["date", "Date", "DATE", "ds", "time", "timestamp"]:
        if c in df.columns:
            return c
    return None  # puede estar en el index


def infer_price_col(df: pd.DataFrame) -> str:
    # orden de preferencia
    candidates = ["close", "Close", "sp500", "price", "adj_close", "Adj Close"]
    for c in candidates:
        if c in df.columns:
            return c

    # fallback: primera numérica
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        raise KeyError("No numeric price column found.")
    return num_cols[0]


def to_weekly(prices: pd.DataFrame, date_col, price_col: str) -> pd.DataFrame:
    """
    Normaliza a DataFrame semanal con columnas: ['date', 'close'].
    - Si date_col es None: usa DatetimeIndex.
    - Si es diario: resample a W-FRI usando último precio.
    """
    if date_col is None:
        if not isinstance(prices.index, pd.DatetimeIndex):
            raise KeyError("No date column and index is not DatetimeIndex.")
        p = prices[[price_col]].copy()
        p["date"] = prices.index
        p = p.rename(columns={price_col: "close"})[["date", "close"]]
    else:
        p = prices[[date_col, price_col]].copy()
        p = p.rename(columns={date_col: "date", price_col: "close"})
        p["date"] = pd.to_datetime(p["date"])

    p = p.sort_values("date").dropna(subset=["close"])

    # detectar densidad: si > 2.5 puntos por semana ≈ diario
    span_weeks = max(1.0, (p["date"].max() - p["date"].min()).days / 7.0)
    points_per_week = len(p) / span_weeks

    if points_per_week > 2.5:
        p = (
            p.set_index("date")["close"]
            .resample("W-FRI")
            .last()
            .dropna()
            .reset_index()
        )

    return p.reset_index(drop=True)


def main(prices_path: str, overlay_path: str, out_csv: str, exposure_col: str):
    prices = pd.read_parquet(prices_path)
    overlay = pd.read_parquet(overlay_path)

    # normalizar overlay
    if "date" not in overlay.columns:
        raise KeyError("Overlay parquet must contain 'date' column.")
    overlay["date"] = pd.to_datetime(overlay["date"])

    if exposure_col not in overlay.columns:
        raise KeyError(
            f"Overlay parquet must contain '{exposure_col}'. "
            f"Available columns: {overlay.columns.tolist()}"
        )

    # normalizar precios -> semanal
    date_col = infer_date_col(prices)  # puede ser None (DatetimeIndex)
    price_col = infer_price_col(prices)
    wk = to_weekly(prices, date_col, price_col)

    # merge y renombrar exposición a nombre estándar
    df = (
        wk.merge(overlay[["date", exposure_col]], on="date", how="inner")
        .sort_values("date")
        .rename(columns={exposure_col: "target_exposure"})
        .reset_index(drop=True)
    )

    if df.empty:
        raise ValueError("Merge produced 0 rows. Check that price dates align with overlay dates.")

    # returns semanales
    df["ret"] = df["close"].pct_change()

    # exposición lag (evitar lookahead)
    df["exposure_lag"] = df["target_exposure"].shift(1).fillna(1.0)

    df["ret_strategy"] = df["ret"] * df["exposure_lag"]
    df["ret_bh"] = df["ret"]
    df = df.dropna(subset=["ret_strategy", "ret_bh"])

    # stats
    n = len(df)
    cagr_strat = (1 + df["ret_strategy"]).prod() ** (52 / n) - 1
    cagr_bh = (1 + df["ret_bh"]).prod() ** (52 / n) - 1

    out = pd.DataFrame(
        {
            "cagr": [cagr_strat, cagr_bh],
            "max_dd": [max_drawdown(df["ret_strategy"]), max_drawdown(df["ret_bh"])],
            "sharpe": [sharpe(df["ret_strategy"]), sharpe(df["ret_bh"])],
            "vol": [df["ret_strategy"].std() * np.sqrt(52), df["ret_bh"].std() * np.sqrt(52)],
            "rows": [n, n],
            "start": [df["date"].min().date().isoformat()] * 2,
            "end": [df["date"].max().date().isoformat()] * 2,
        },
        index=["strategy_overlay", "buy_hold"],
    )

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv)

    print("=== Market Stress Overlay Backtest (v6) ===")
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prices", required=True, help="Parquet prices (daily or weekly).")
    p.add_argument("--overlay", required=True, help="Overlay parquet path.")
    p.add_argument("--out", required=True, help="Output CSV path.")
    p.add_argument(
        "--exposure-col",
        default="target_exposure",
        help="Which exposure column to use from overlay parquet (e.g., target_exposure or target_exposure_h).",
    )
    args = p.parse_args()

    main(args.prices, args.overlay, args.out, args.exposure_col)
