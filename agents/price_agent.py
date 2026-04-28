"""
MarketMind — Price Agent

Fetches OHLCV data and computes RSI, MACD, and Bollinger Bands.
Passes the full technical summary to the LLM for signal generation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

from agents import SIGNAL_SCHEMA, llm, llm_retry, parse_json
from config import ANALYSIS
from logger import get_logger
from state import AgentSignal, MarketState, TechnicalIndicators

log = get_logger("price_agent")


# ---------------------------------------------------------------------------
# Technical indicator helpers
# ---------------------------------------------------------------------------

def _compute_rsi(close: pd.Series, period: int = 14) -> Optional[float]:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    val = rsi.iloc[-1]
    return round(float(val), 2) if pd.notna(val) else None


def _compute_macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> Dict[str, Optional[float]]:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line

    def _last(s: pd.Series) -> Optional[float]:
        v = s.iloc[-1]
        return round(float(v), 4) if pd.notna(v) else None

    return {
        "macd": _last(macd_line),
        "macd_signal": _last(signal_line),
        "macd_hist": _last(histogram),
    }


def _compute_bollinger(
    close: pd.Series,
    period: int = 20,
    n_std: float = 2.0,
) -> Dict[str, Optional[float]]:
    mid = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = mid + n_std * std
    lower = mid - n_std * std

    def _last(s: pd.Series) -> Optional[float]:
        v = s.iloc[-1]
        return round(float(v), 4) if pd.notna(v) else None

    return {
        "bb_upper": _last(upper),
        "bb_middle": _last(mid),
        "bb_lower": _last(lower),
    }


def _ohlcv_records(data: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert yfinance DataFrame to a list of OHLCV dicts for charting."""
    records = []
    for ts, row in data.iterrows():
        def _f(col: str) -> Optional[float]:
            try:
                v = row[col]
                if hasattr(v, "__len__"):
                    v = float(v.iloc[0])
                return round(float(v), 4) if pd.notna(v) else None
            except Exception:
                return None

        records.append({
            "date": ts.strftime("%Y-%m-%d") if hasattr(ts, "strftime") else str(ts),
            "open": _f("Open"),
            "high": _f("High"),
            "low": _f("Low"),
            "close": _f("Close"),
            "volume": _f("Volume"),
        })
    return records


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

@llm_retry
def _call_llm(prompt: str) -> str:
    return llm.invoke(prompt).content


def price_agent(state: MarketState) -> Dict[str, Any]:
    ticker = state["ticker"].upper()
    log.info(f"[{ticker}] Running price analysis over {ANALYSIS.price_lookback_days}")

    # --- Fetch data ---
    data = yf.download(
        ticker,
        period=ANALYSIS.price_lookback_days,
        interval=ANALYSIS.price_interval,
        progress=False,
        auto_adjust=True,
    )

    if data.empty or len(data) < ANALYSIS.min_price_bars:
        log.warning(f"[{ticker}] Insufficient price data ({len(data)} bars)")
        return {
            "agent_signals": [AgentSignal(
                agent="price",
                signal="NEUTRAL",
                confidence=0.0,
                summary="Insufficient price data for technical analysis.",
                raw_data={},
            )],
            "error_log": [f"price_agent: insufficient data for {ticker}"],
        }

    # --- Normalise Close series ---
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.squeeze()
    close = close.dropna()

    volume = data["Volume"]
    if isinstance(volume, pd.DataFrame):
        volume = volume.squeeze()

    # --- Compute indicators ---
    rsi = _compute_rsi(close, ANALYSIS.rsi_period)
    macd_vals = _compute_macd(close, ANALYSIS.macd_fast, ANALYSIS.macd_slow, ANALYSIS.macd_signal)
    bb_vals = _compute_bollinger(close, ANALYSIS.bb_period, ANALYSIS.bb_std)

    current_price = round(float(close.iloc[-1]), 4)
    start_price = round(float(close.iloc[0]), 4)
    change_pct = round((current_price - start_price) / start_price * 100, 2)
    vol_avg = round(float(volume.mean()), 0) if not volume.empty else None
    vol_trend = round(float(volume.iloc[-5:].mean() / volume.mean()), 2) if vol_avg else None

    indicators = TechnicalIndicators(
        rsi=rsi,
        macd=macd_vals["macd"],
        macd_signal=macd_vals["macd_signal"],
        macd_hist=macd_vals["macd_hist"],
        bb_upper=bb_vals["bb_upper"],
        bb_middle=bb_vals["bb_middle"],
        bb_lower=bb_vals["bb_lower"],
        current_price=current_price,
        change_pct_30d=change_pct,
        volume_avg=vol_avg,
    )

    # --- LLM signal ---
    prompt = f"""You are a professional quantitative analyst. Analyze these technical indicators for {ticker}:

Price Change (90d): {change_pct:+.2f}%
Current Price: ${current_price:,.4f}
RSI (14): {rsi if rsi is not None else 'N/A'}
MACD Line: {macd_vals['macd']}, Signal: {macd_vals['macd_signal']}, Histogram: {macd_vals['macd_hist']}
Bollinger Bands → Upper: {bb_vals['bb_upper']}, Mid: {bb_vals['bb_middle']}, Lower: {bb_vals['bb_lower']}
Volume Trend (recent vs avg): {vol_trend}x

RSI interpretation: <30=oversold (bullish), >70=overbought (bearish)
MACD interpretation: histogram > 0 = bullish momentum; < 0 = bearish
Price vs BB: near upper band = overbought, near lower = oversold

{SIGNAL_SCHEMA}"""

    raw = _call_llm(prompt)
    res = parse_json(raw)

    price_history = _ohlcv_records(data)

    log.info(f"[{ticker}] Price signal: {res.get('signal')} (conf={res.get('confidence')})")

    return {
        "agent_signals": [AgentSignal(
            agent="price",
            signal=res.get("signal", "NEUTRAL"),
            confidence=float(res.get("confidence", 0.0)),
            summary=res.get("summary", ""),
            raw_data={
                "change_pct": change_pct,
                "current_price": current_price,
                "rsi": rsi,
                "macd_hist": macd_vals["macd_hist"],
                "vol_trend": vol_trend,
            },
        )],
        "price_history": price_history,
        "technical_indicators": indicators,
        "error_log": [],
    }
