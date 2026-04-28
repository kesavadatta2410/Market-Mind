"""
MarketMind — Shared LangGraph State

All agents read from and write to this shared state object.
"""

from __future__ import annotations

import operator
from typing import Any, Dict, List, Optional

from typing_extensions import Annotated, TypedDict


class AgentSignal(TypedDict):
    """Output produced by a single specialist agent."""
    agent: str
    signal: str          # BULLISH | BEARISH | NEUTRAL
    confidence: float    # 0.0 – 1.0
    summary: str
    raw_data: Dict[str, Any]


class TechnicalIndicators(TypedDict):
    """Computed technical indicator values for the price chart panel."""
    rsi: Optional[float]
    macd: Optional[float]
    macd_signal: Optional[float]
    macd_hist: Optional[float]
    bb_upper: Optional[float]
    bb_middle: Optional[float]
    bb_lower: Optional[float]
    current_price: Optional[float]
    change_pct_30d: Optional[float]
    volume_avg: Optional[float]


class MacroIndicators(TypedDict):
    """Live macroeconomic data fetched from FRED."""
    fed_funds_rate: Optional[float]
    cpi_yoy: Optional[float]
    unemployment: Optional[float]
    gdp_growth: Optional[float]
    treasury_10yr: Optional[float]
    vix: Optional[float]


class RiskMetrics(TypedDict):
    """Statistical risk metrics computed from price history."""
    volatility_annualized: Optional[float]
    sharpe_ratio: Optional[float]
    max_drawdown: Optional[float]
    var_95: Optional[float]       # Value at Risk (95% confidence, 1-day)


class MarketState(TypedDict):
    """The complete shared state passed through the LangGraph pipeline."""

    # --- Input ---
    ticker: str
    asset_type: str                      # "stock" | "crypto"

    # --- Agent outputs (accumulate via operator.add) ---
    agent_signals: Annotated[List[AgentSignal], operator.add]

    # --- Enriched data populated by individual agents ---
    price_history: Optional[List[Dict[str, Any]]]      # OHLCV list for charting
    technical_indicators: Optional[TechnicalIndicators]
    macro_indicators: Optional[MacroIndicators]
    risk_metrics: Optional[RiskMetrics]

    # --- Final synthesis output ---
    final_verdict: Optional[str]         # BUY | HOLD | SELL
    final_confidence: Optional[float]
    reasoning: Optional[str]             # LLM-generated thesis paragraph
    signal_breakdown: Optional[Dict[str, Any]]

    # --- Metadata ---
    analysis_timestamp: Optional[str]
    error_log: Annotated[List[str], operator.add]
