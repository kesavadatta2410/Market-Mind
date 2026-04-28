"""
MarketMind — Risk Agent

Computes statistical risk metrics (volatility, Sharpe, max drawdown, VaR)
from the price history populated by the Price Agent.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from agents import SIGNAL_SCHEMA, llm, llm_retry, parse_json
from logger import get_logger
from state import AgentSignal, MarketState, RiskMetrics

log = get_logger("risk_agent")

_TRADING_DAYS = 252
_RISK_FREE_RATE = 0.05  # approximate annualised risk-free rate


def _extract_close_returns(price_history: List[Dict]) -> Optional[np.ndarray]:
    """Extract log returns from the OHLCV price history list."""
    closes = []
    for bar in price_history:
        c = bar.get("close")
        if c is not None:
            closes.append(float(c))
    if len(closes) < 10:
        return None
    prices = np.array(closes)
    returns = np.diff(np.log(prices))
    return returns


def _compute_risk_metrics(returns: np.ndarray) -> RiskMetrics:
    vol_daily = float(np.std(returns))
    vol_annual = round(vol_daily * np.sqrt(_TRADING_DAYS) * 100, 2)

    mean_daily = float(np.mean(returns))
    sharpe = round(
        (mean_daily * _TRADING_DAYS - _RISK_FREE_RATE)
        / (vol_daily * np.sqrt(_TRADING_DAYS) + 1e-9),
        2,
    )

    # Max drawdown
    prices_idx = np.exp(np.cumsum(returns))
    peak = np.maximum.accumulate(prices_idx)
    dd = (prices_idx - peak) / (peak + 1e-9)
    max_dd = round(float(dd.min()) * 100, 2)

    # Value at Risk (95%, 1-day, parametric)
    var_95 = round(float(np.percentile(returns, 5)) * 100, 2)

    return RiskMetrics(
        volatility_annualized=vol_annual,
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        var_95=var_95,
    )


@llm_retry
def _call_llm(prompt: str) -> str:
    return llm.invoke(prompt).content


def risk_agent(state: MarketState) -> Dict[str, Any]:
    ticker = state["ticker"].upper()
    price_history = state.get("price_history") or []

    log.info(f"[{ticker}] Computing statistical risk metrics")

    returns = _extract_close_returns(price_history)

    if returns is None:
        log.warning(f"[{ticker}] Not enough price history for risk computation")
        return {
            "agent_signals": [AgentSignal(
                agent="risk",
                signal="NEUTRAL",
                confidence=0.0,
                summary="Insufficient price history to compute risk metrics.",
                raw_data={},
            )],
            "risk_metrics": RiskMetrics(
                volatility_annualized=None,
                sharpe_ratio=None,
                max_drawdown=None,
                var_95=None,
            ),
            "error_log": [f"risk_agent: insufficient data for {ticker}"],
        }

    metrics = _compute_risk_metrics(returns)

    def _fmt(v, suffix=""):
        return f"{v}{suffix}" if v is not None else "N/A"

    prompt = f"""You are a quantitative risk analyst. Evaluate the risk profile for {ticker}:

Annualised Volatility: {_fmt(metrics['volatility_annualized'], '%')}  (>50% = high risk for crypto; >30% = high for stocks)
Sharpe Ratio:          {_fmt(metrics['sharpe_ratio'])}               (>1 = good risk-adjusted return; <0 = loss-making)
Max Drawdown:          {_fmt(metrics['max_drawdown'], '%')}           (e.g. -40% = historically lost 40% from peak)
1-Day VaR (95%):       {_fmt(metrics['var_95'], '%')}                (worst expected 1-day loss with 95% confidence)

Based on these metrics, assess the risk level:
- BULLISH: low volatility, positive Sharpe, manageable drawdown → risk-on environment
- BEARISH: high volatility, negative Sharpe, large drawdown → risk-off / high risk
- NEUTRAL: moderate metrics

{SIGNAL_SCHEMA}"""

    raw = _call_llm(prompt)
    res = parse_json(raw)

    log.info(f"[{ticker}] Risk signal: {res.get('signal')} (conf={res.get('confidence')})")

    return {
        "agent_signals": [AgentSignal(
            agent="risk",
            signal=res.get("signal", "NEUTRAL"),
            confidence=float(res.get("confidence", 0.0)),
            summary=res.get("summary", ""),
            raw_data=dict(metrics),
        )],
        "risk_metrics": metrics,
        "error_log": [],
    }
