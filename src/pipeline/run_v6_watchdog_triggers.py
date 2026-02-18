import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def zscore(s: pd.Series, window: int = 52, minp: int = 26) -> pd.Series:
    r = s.rolling(window, min_periods=minp)
    return (s - r.mean()) / r.std()


def load_macro_weekly(macro_path: str) -> pd.DataFrame:
    m = pd.read_parquet(macro_path)
    if "date" in m.columns:
        m["date"] = pd.to_datetime(m["date"])
        m = m.set_index("date").sort_index()
    else:
        if not isinstance(m.index, pd.DatetimeIndex):
            raise ValueError("macro parquet must have 'date' col or DatetimeIndex")
        m = m.sort_index()

    # weekly alignment
    m = m.resample("W-FRI").last()
    return m


def macro_risk_score(m: pd.DataFrame) -> pd.DataFrame:
    """
    Score simple (0..1) basado en condiciones financieras / liquidez.
    Ojo: es un watchdog, no un modelo estructural perfecto.
    """
    out = pd.DataFrame(index=m.index)

    # Liquidez
    for col in ["balance_sheet", "tga", "rrp"]:
        if col in m.columns:
            out[f"{col}_z"] = zscore(m[col].astype(float))
        else:
            out[f"{col}_z"] = np.nan

    # Otros (si existen)
    for col in ["yield_10y", "yield_2y", "yield_3m", "hy_oas", "ig_oas", "baa_spread", "fci", "vix"]:
        if col in m.columns:
            out[f"{col}_z"] = zscore(m[col].astype(float))
        else:
            out[f"{col}_z"] = np.nan

    # Señales binarias (reglas simples)
    signals = pd.DataFrame(index=m.index)

    signals["fci_tight"] = (out["fci_z"] > 0.75) if "fci_z" in out.columns else False
    signals["hy_stress"] = (out["hy_oas_z"] > 0.75) if "hy_oas_z" in out.columns else False
    signals["vix_stress"] = (out["vix_z"] > 0.75) if "vix_z" in out.columns else False

    # Liquidez drenándose: balance_sheet baja y (tga o rrp) suben
    signals["liquidity_drain"] = (
        (out["balance_sheet_z"] < -0.25) &
        ((out["tga_z"] > 0.25) | (out["rrp_z"] > 0.25))
    )
    
    out["macro_active_signals"] = signals.astype(int).sum(axis=1)

    # opcional: guardar el detalle (0/1) para debug
    for c in signals.columns:
        out[f"sig_{c}"] = signals[c].astype(int)

    active = signals.astype(int)
    out["macro_risk_score"] = active.mean(axis=1)

    out["macro_regime"] = pd.cut(
        out["macro_risk_score"],
        bins=[-0.01, 0.25, 0.50, 1.01],
        labels=["Low", "Medium", "High"]
    )

    return out


def load_market_pred(pred_oos_path: str) -> pd.DataFrame:
    p = pd.read_parquet(pred_oos_path).copy()
    if "date" in p.columns:
        p["date"] = pd.to_datetime(p["date"])
    else:
        if isinstance(p.index, pd.DatetimeIndex):
            p = p.reset_index().rename(columns={"index": "date"})
            p["date"] = pd.to_datetime(p["date"])
        else:
            raise ValueError("pred_oos must have 'date' column or DatetimeIndex")
    return p.sort_values("date")


def load_overlay(overlay_path: str) -> pd.DataFrame:
    o = pd.read_parquet(overlay_path).copy()
    o["date"] = pd.to_datetime(o["date"])
    return o.sort_values("date")


def append_history(latest_df: pd.DataFrame, history_path: str) -> None:
    path = Path(history_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    latest_df2 = latest_df.copy()
    latest_df2["date"] = pd.to_datetime(latest_df2["date"])

    if path.exists():
        hist = pd.read_csv(path)
        if "date" in hist.columns:
            hist["date"] = pd.to_datetime(hist["date"])
        out = pd.concat([hist, latest_df2], ignore_index=True)
        out = out.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    else:
        out = latest_df2

    out.to_csv(path, index=False)


def main(
    macro_path: str,
    pred_oos: str,
    overlay_path: str,
    out_latest: str,
    out_history: str | None,
    market_thr: float,
    market_confirm: int,
    macro_high_thr: float
) -> None:

    # --- MACRO ---
    m = load_macro_weekly(macro_path)
    ms = macro_risk_score(m)

    # --- MARKET ---
    pred = load_market_pred(pred_oos)

    # infer proba column
    proba_col = None
    if "proba" in pred.columns:
        proba_col = "proba"
    elif "proba_raw_oos" in pred.columns:
        proba_col = "proba_raw_oos"
    else:
        cands = [c for c in pred.columns if "proba" in c.lower()]
        if cands:
            proba_col = cands[0]
    if proba_col is None:
        raise KeyError(f"No proba column found in {pred_oos}. cols={pred.columns.tolist()}")

    pred["market_stress_flag"] = pred[proba_col] >= market_thr
    pred["market_stress_confirm"] = pred["market_stress_flag"].rolling(market_confirm).sum() >= market_confirm

    # overlay
    overlay = load_overlay(overlay_path)
    overlay["regime_change"] = overlay["overlay_regime"].ne(overlay["overlay_regime"].shift(1))

    # --- Latest merge ---
    latest_date = min(pred["date"].max(), overlay["date"].max(), ms.index.max())
    pred_last = pred.iloc[-1]
    ov_last = overlay.iloc[-1]
    ms_last = ms.iloc[-1]

    trigger_market = bool(pred_last["market_stress_flag"])
    trigger_market_confirmed = bool(pred_last["market_stress_confirm"])
    trigger_overlay_defensive = str(ov_last["overlay_regime"]) in ["Defensive", "Risk OFF"]
    trigger_macro_high = float(ms_last["macro_risk_score"]) >= macro_high_thr

    trigger_resume = (
        trigger_market_confirmed
        or trigger_overlay_defensive
        or (trigger_macro_high and trigger_market)
    )

    latest = pd.DataFrame([{
        "date": latest_date,
        "market_proba": float(pred_last[proba_col]),
        "market_thr": float(market_thr),
        "market_flag": trigger_market,
        "market_confirmed": trigger_market_confirmed,
        "overlay_regime": str(ov_last["overlay_regime"]),
        "overlay_exposure": float(ov_last.get("target_exposure", np.nan)),
        "macro_risk_score": float(ms_last["macro_risk_score"]),
        "macro_regime": str(ms_last["macro_regime"]),
        "trigger_resume": bool(trigger_resume),
        "macro_active_signals": int(ms_last.get("macro_active_signals", 0)),
        "sig_fci_tight": int(ms_last.get("sig_fci_tight", 0)),
        "sig_hy_stress": int(ms_last.get("sig_hy_stress", 0)),
        "sig_vix_stress": int(ms_last.get("sig_vix_stress", 0)),
        "sig_liquidity_drain": int(ms_last.get("sig_liquidity_drain", 0)),
    }])

    Path(out_latest).parent.mkdir(parents=True, exist_ok=True)
    latest.to_csv(out_latest, index=False)

    if out_history:
        append_history(latest, out_history)

    print("=== RegimeFlow Watchdog ===")
    print(latest.to_string(index=False))

    # exit code útil para automatización
    raise SystemExit(2 if trigger_resume else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--macro", required=True, help="data/raw/macro_raw.parquet")
    ap.add_argument("--pred-oos", required=True, help="outputs/market_stress_pred_oos_*.parquet")
    ap.add_argument("--overlay", required=True, help="outputs/market_stress_overlay_*.parquet")
    ap.add_argument("--out-latest", default="outputs/watchdog_latest.csv")
    ap.add_argument("--out-history", default="outputs/watchdog_history.csv")
    ap.add_argument("--market-thr", type=float, default=0.67)
    ap.add_argument("--market-confirm", type=int, default=2, help="weeks confirming above threshold")
    ap.add_argument("--macro-high-thr", type=float, default=0.50, help="macro_risk_score threshold for High-ish")
    args = ap.parse_args()

    main(
        macro_path=args.macro,
        pred_oos=args.pred_oos,
        overlay_path=args.overlay,
        out_latest=args.out_latest,
        out_history=args.out_history,
        market_thr=args.market_thr,
        market_confirm=args.market_confirm,
        macro_high_thr=args.macro_high_thr,
    )
