"""
MarketMind — Centralized Configuration
All environment variables, model settings, and runtime constants live here.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# Environment variable loading with validation
# ---------------------------------------------------------------------------

def _require(key: str) -> str:
    """Return env var value or abort with a clear message."""
    val = os.getenv(key, "").strip()
    if not val:
        sys.exit(
            f"[MarketMind] FATAL: Environment variable '{key}' is missing or empty.\n"
            f"  Copy .env.example → .env and fill in your API keys."
        )
    return val


def _optional(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


# ---------------------------------------------------------------------------
# API Keys
# ---------------------------------------------------------------------------

GROQ_API_KEY: str = _require("GROQ_API_KEY")
NEWS_API_KEY: str = _optional("NEWS_API_KEY")   # graceful degradation if missing
FRED_API_KEY: str = _optional("FRED_API_KEY")   # graceful degradation if missing


# ---------------------------------------------------------------------------
# LLM Settings
# ---------------------------------------------------------------------------

@dataclass
class LLMConfig:
    model: str = "llama-3.3-70b-versatile"
    temperature: float = 0.1
    max_retries: int = 3
    retry_delay: float = 1.5  # seconds between retries


LLM = LLMConfig()


# ---------------------------------------------------------------------------
# Analysis Settings
# ---------------------------------------------------------------------------

@dataclass
class AnalysisConfig:
    price_lookback_days: str = "90d"       # yfinance period string
    price_interval: str = "1d"
    news_article_count: int = 15
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    min_price_bars: int = 30               # minimum candles required for analysis


ANALYSIS = AnalysisConfig()


# ---------------------------------------------------------------------------
# Coin ID mapping — CoinGecko uses full names, not ticker symbols
# ---------------------------------------------------------------------------

COIN_ID_MAP: Dict[str, str] = {
    "BTC": "bitcoin",
    "ETH": "ethereum",
    "SOL": "solana",
    "BNB": "binancecoin",
    "XRP": "ripple",
    "ADA": "cardano",
    "DOGE": "dogecoin",
    "AVAX": "avalanche-2",
    "DOT": "polkadot",
    "MATIC": "matic-network",
    "LINK": "chainlink",
    "UNI": "uniswap",
    "LTC": "litecoin",
    "ATOM": "cosmos",
    "TRX": "tron",
    "NEAR": "near",
    "APT": "aptos",
    "ARB": "arbitrum",
    "OP": "optimism",
    "SUI": "sui",
}

# Tickers known to be cryptocurrencies (for asset_type auto-detection)
KNOWN_CRYPTO_TICKERS: List[str] = list(COIN_ID_MAP.keys())

# ---------------------------------------------------------------------------
# FRED Series IDs for macro data
# ---------------------------------------------------------------------------

FRED_SERIES: Dict[str, str] = {
    "fed_funds_rate": "FEDFUNDS",
    "cpi_yoy": "CPIAUCSL",
    "unemployment": "UNRATE",
    "gdp_growth": "A191RL1Q225SBEA",
    "10yr_treasury": "DGS10",
    "vix": "VIXCLS",
}

# ---------------------------------------------------------------------------
# UI / Display
# ---------------------------------------------------------------------------

APP_TITLE = "MarketMind AI"
APP_SUBTITLE = "Multi-Agent Financial Intelligence Platform"
APP_VERSION = "2.0.0"
