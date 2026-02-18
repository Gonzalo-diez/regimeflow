from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DrawdownTargetSpec:
    """
    Define a stress event as: within the next H weeks, does the price fall
    at least `dd_threshold` from the current week's price?

    Example:
      dd_threshold = -0.10  ->  "falls 10% or more"
      horizon_weeks = 12     ->  over the next 12 weeks
    """
    horizon_weeks: int
    dd_threshold: float = -0.10  # negative number (e.g., -0.10 == -10%)
    prefix: str = "stress_dd"

    def col_name(self) -> str:
        thr_pct = int(round(abs(self.dd_threshold) * 100))
        return f"{self.prefix}_{thr_pct}_{self.horizon_weeks}w"


def _ensure_sorted(df: pd.DataFrame, date_col: str | None) -> pd.DataFrame:
    if date_col is None:
        # Assume index is already ordered by time; if not, sort it.
        if not df.index.is_monotonic_increasing:
            return df.sort_index()
        return df
    if date_col not in df.columns:
        raise KeyError(f"date_col='{date_col}' not in df.columns")
    return df.sort_values(date_col)


def add_drawdown_targets(
    df: pd.DataFrame,
    price_col: str = "sp500",
    specs: Sequence[DrawdownTargetSpec] | None = None,
    horizons_weeks: Iterable[int] = (4, 12),
    dd_threshold: float = -0.10,
    date_col: str | None = None,
    min_valid_price: float = 1e-9,
) -> pd.DataFrame:
    """
    Adds drawdown-based stress targets to a weekly DataFrame.

    Stress(t, H) = 1 if min_{k=1..H} ( price[t+k] / price[t] - 1 ) <= dd_threshold
                 = 0 otherwise

    Notes:
    - Excludes the current week from the future window (k starts at 1).
    - Leaves NaN at the tail where there isn't enough future data.
    - Works with weekly closes; you decide your weekly sampling upstream.

    Parameters
    ----------
    df : pd.DataFrame
        Weekly dataset.
    price_col : str
        Column with the weekly price level (e.g., S&P500 close).
    specs : list[DrawdownTargetSpec] | None
        If provided, uses these exact specs.
    horizons_weeks : iterable[int]
        Used only when specs is None.
    dd_threshold : float
        Used only when specs is None. Must be negative to represent drawdown.
    date_col : str | None
        If provided, df will be sorted by this column. Otherwise uses index order.
    min_valid_price : float
        Safety floor to avoid division issues.

    Returns
    -------
    pd.DataFrame
        Copy of df with added target columns.
    """
    if price_col not in df.columns:
        raise KeyError(f"price_col='{price_col}' not in df.columns")

    if dd_threshold >= 0:
        raise ValueError("dd_threshold must be negative (e.g., -0.10 for -10%).")

    out = _ensure_sorted(df.copy(), date_col=date_col)

    price = pd.to_numeric(out[price_col], errors="coerce").astype(float)

    # Basic sanity: avoid division by zero / negative (shouldn't happen for indices)
    bad_price = price.isna() | (price <= min_valid_price)
    if bad_price.any():
        # Keep things explicit: we won't "fix" prices silently.
        # Targets will naturally become NaN wherever price is invalid.
        pass

    if specs is None:
        specs = [DrawdownTargetSpec(h, dd_threshold=dd_threshold) for h in horizons_weeks]

    for spec in specs:
        H = int(spec.horizon_weeks)
        if H <= 0:
            raise ValueError(f"horizon_weeks must be > 0, got {H}")

        # Future minimum price over next H weeks, excluding current week:
        # - shift(-1): align t+1 at row t
        # - rolling(H): window over t+1..t+H
        future_min = price.shift(-1).rolling(window=H, min_periods=H).min()

        # Worst future return from today within horizon
        worst_future_ret = (future_min / price) - 1.0

        col = spec.col_name()
        out[col] = np.where(worst_future_ret <= spec.dd_threshold, 1.0, 0.0)

        # Not enough future data -> NaN
        out.loc[future_min.isna() | price.isna(), col] = np.nan

    return out


if __name__ == "__main__":
    # Quick self-test (not a full unit test)
    # Create a toy weekly series and verify target logic visually.
    toy = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-03", periods=20, freq="W-FRI"),
            "sp500": [100, 102, 101, 98, 95, 96, 94, 93, 97, 99, 103, 104, 106, 105, 107, 110, 109, 111, 112, 113],
        }
    )
    toy = add_drawdown_targets(
        toy,
        price_col="sp500",
        horizons_weeks=(4, 12),
        dd_threshold=-0.10,
        date_col="date",
    )
    print(toy.tail(10).to_string(index=False))