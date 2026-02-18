# src/config/config.py
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("API_KEY")

# Rango de datos
START_DATE = "2000-01-01"
END_DATE = datetime.today().strftime("%Y-%m-%d")

# Modelo
N_CLUSTERS = 4
RANDOM_STATE = 42

# Paths base
ROOT_DIR = Path(__file__).resolve().parents[2]  # carpeta RegimeFlow
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_DIR = ROOT_DIR / "features"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

# FRED
FRED_API_KEY = api_key

FRED_SERIES = {
    # Política monetaria / liquidez
    "fed_funds": "FEDFUNDS",      # Effective Federal Funds Rate
    "balance_sheet": "WALCL",     # Fed balance sheet total assets
    "rrp": "RRPONTSYD",           # Overnight reverse repos (legacy key)
    "on_rrp": "RRPONTSYD",        # Overnight reverse repos (nombre más claro)
    "tga": "WTREGEN",             # Treasury General Account
    "m2": "M2SL",                 # M2 money stock

    # Mercado de tasas (curva)
    "yield_2y": "DGS2",           # 2-Year Treasury Constant Maturity
    "yield_10y": "DGS10",         # 10-Year Treasury Constant Maturity
    "yield_3m": "DGS3MO",         # 3-Month Treasury Bill

    # Mercado laboral / real
    "unemployment": "UNRATE",     # Civilian Unemployment Rate

    # Inflación (nivel, luego haces YoY en el builder)
    "cpi": "CPIAUCSL",            # CPI All Urban Consumers: All Items :contentReference[oaicite:1]{index=1}

    # Riesgo financiero y crédito
    "vix": "VIXCLS",              # VIX index
    "fci": "NFCI",                # Chicago Fed National Financial Conditions Index
    "hy_oas": "BAMLH0A0HYM2EY",   # High Yield OAS / Effective Yield (ya lo tenías)
    "ig_oas": "BAMLC0A0CM",       # Investment Grade OAS
    "baa_spread": "BAA10Y",       # Moody’s Baa – 10Y Treasury spread :contentReference[oaicite:2]{index=2}

    # Divisa
    "dxy": "DTWEXBGS",            # Nominal Broad Dollar Index
}

# Mercado
SP500_TICKER = "^GSPC"