"""
MarketMind — Macro Agent

Fetches live macroeconomic indicators from the FRED API
and asks the LLM to assess the macro environment's impact on the target asset.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from agents import SIGNAL_SCHEMA, llm, llm_retry, parse_json
from config import FRED_API_KEY, FRED_SERIES
from logger import get_logger
from state import AgentSignal, MacroIndicators, MarketState

log = get_logger("macro_agent")


def _fetch_fred_series(series_id: str, limit: int = 1) -> Optional[float]:
    """Fetch the most recent value for a FRED time series."""
    if not FRED_API_KEY:
        return None
    try:
        import requests
        url = "https://api.stlouisfed.org/fred/series/observations"
        params = {
            "series_id": series_id,
            "api_key": FRED_API_KEY,
            "file_type": "json",
            "sort_order": "desc",
            "limit": limit,
        }
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        obs = resp.json().get("observations", [])
        if obs:
            val_str = obs[0].get("value", ".")
            return float(val_str) if val_str not in (".", "") else None
    except Exception as exc:
        log.warning(f"FRED fetch failed for '{series_id}': {exc}")
    return None


def _fetch_macro_indicators() -> MacroIndicators:
    """Fetch all tracked FRED macro series in parallel-ish fashion."""
    if not FRED_API_KEY:
        log.warning("FRED_API_KEY not set — using static macro context")
        return MacroIndicators(
            fed_funds_rate=None,
            cpi_yoy=None,
            unemployment=None,
            gdp_growth=None,
            treasury_10yr=None,
            vix=None,
        )

    return MacroIndicators(
        fed_funds_rate=_fetch_fred_series(FRED_SERIES["fed_funds_rate"]),
        cpi_yoy=_fetch_fred_series(FRED_SERIES["cpi_yoy"]),
        unemployment=_fetch_fred_series(FRED_SERIES["unemployment"]),
        gdp_growth=_fetch_fred_series(FRED_SERIES["gdp_growth"]),
        treasury_10yr=_fetch_fred_series(FRED_SERIES["10yr_treasury"]),
        vix=_fetch_fred_series(FRED_SERIES["vix"]),
    )


def _fmt(v: Optional[float], suffix: str = "%") -> str:
    return f"{v:.2f}{suffix}" if v is not None else "N/A"


@llm_retry
def _call_llm(prompt: str) -> str:
    return llm.invoke(prompt).content


def macro_agent(state: MarketState) -> Dict[str, Any]:
    ticker = state["ticker"].upper()
    asset_type = state.get("asset_type", "stock")
    log.info(f"[{ticker}] Fetching live macro indicators from FRED")

    macro = _fetch_macro_indicators()

    prompt = f"""You are a macro-economic analyst. Evaluate the current macro environment
for its impact on {ticker} ({asset_type}):

Federal Funds Rate:    {_fmt(macro.get('fed_funds_rate'))}  (high = restrictive for equities/crypto)
CPI (YoY Inflation):  {_fmt(macro.get('cpi_yoy'))}          (>4% = pressures valuations)
Unemployment Rate:    {_fmt(macro.get('unemployment'))}      (<4% = strong labor market)
GDP Growth (QoQ):     {_fmt(macro.get('gdp_growth'))}        (negative = recessionary)
10-Year Treasury:     {_fmt(macro.get('treasury_10yr'))}     (rising = equity headwind)
VIX (Fear Index):     {_fmt(macro.get('vix'), suffix='')}   (>25 = elevated fear)

Asset context: {'Crypto is sensitive to risk appetite and rate policy.' if asset_type == 'crypto' else 'Equities are sensitive to rates, earnings, and macro growth.'}

Assess whether macro conditions are net positive (BULLISH), negative (BEARISH), or neutral (NEUTRAL)
for investing in this asset right now.

{SIGNAL_SCHEMA}"""

    raw = _call_llm(prompt)
    res = parse_json(raw)

    log.info(f"[{ticker}] Macro signal: {res.get('signal')} (conf={res.get('confidence')})")

    return {
        "agent_signals": [AgentSignal(
            agent="macro",
            signal=res.get("signal", "NEUTRAL"),
            confidence=float(res.get("confidence", 0.0)),
            summary=res.get("summary", ""),
            raw_data=dict(macro),
        )],
        "macro_indicators": macro,
        "error_log": [],
    }
