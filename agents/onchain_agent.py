"""
MarketMind — On-Chain Agent

Fetches real CoinGecko market data for supported cryptocurrencies.
Gracefully skips for stock tickers.
"""

from __future__ import annotations

from typing import Any, Dict

from agents import SIGNAL_SCHEMA, llm, llm_retry, parse_json
from config import COIN_ID_MAP
from logger import get_logger
from state import AgentSignal, MarketState

log = get_logger("onchain_agent")


def _fetch_coin_data(coin_id: str) -> Dict[str, Any]:
    """Fetch market data from CoinGecko. Returns empty dict on failure."""
    try:
        from pycoingecko import CoinGeckoAPI
        cg = CoinGeckoAPI()
        data = cg.get_coin_by_id(
            id=coin_id,
            localization=False,
            tickers=False,
            community_data=False,
            developer_data=False,
        )
        market = data.get("market_data", {})
        return {
            "price_usd": market.get("current_price", {}).get("usd"),
            "market_cap_usd": market.get("market_cap", {}).get("usd"),
            "volume_24h_usd": market.get("total_volume", {}).get("usd"),
            "price_change_24h_pct": market.get("price_change_percentage_24h"),
            "price_change_7d_pct": market.get("price_change_percentage_7d"),
            "price_change_30d_pct": market.get("price_change_percentage_30d"),
            "circulating_supply": market.get("circulating_supply"),
            "total_supply": market.get("total_supply"),
            "ath": market.get("ath", {}).get("usd"),
            "ath_change_pct": market.get("ath_change_percentage", {}).get("usd"),
        }
    except Exception as exc:
        log.warning(f"CoinGecko fetch failed for '{coin_id}': {exc}")
        return {}


@llm_retry
def _call_llm(prompt: str) -> str:
    return llm.invoke(prompt).content


def onchain_agent(state: MarketState) -> Dict[str, Any]:
    ticker = state["ticker"].upper()
    asset_type = state.get("asset_type", "stock")

    # Skip for non-crypto assets
    coin_id = COIN_ID_MAP.get(ticker)
    if asset_type != "crypto" or not coin_id:
        log.info(f"[{ticker}] Not a tracked crypto — skipping on-chain analysis")
        return {
            "agent_signals": [AgentSignal(
                agent="onchain",
                signal="NEUTRAL",
                confidence=0.5,
                summary="On-chain analysis not applicable for this asset type.",
                raw_data={"skipped": True},
            )],
            "error_log": [],
        }

    log.info(f"[{ticker}] Fetching CoinGecko data for coin_id='{coin_id}'")
    data = _fetch_coin_data(coin_id)

    if not data:
        return {
            "agent_signals": [AgentSignal(
                agent="onchain",
                signal="NEUTRAL",
                confidence=0.0,
                summary="On-chain data unavailable — CoinGecko API may be rate-limited.",
                raw_data={},
            )],
            "error_log": [f"onchain_agent: no data retrieved for {coin_id}"],
        }

    def _fmt(v, prefix="", suffix="", decimals=2):
        if v is None:
            return "N/A"
        if abs(v) >= 1e9:
            return f"{prefix}{v/1e9:.{decimals}f}B{suffix}"
        if abs(v) >= 1e6:
            return f"{prefix}{v/1e6:.{decimals}f}M{suffix}"
        return f"{prefix}{v:,.{decimals}f}{suffix}"

    prompt = f"""You are a crypto market analyst. Evaluate on-chain and market data for {ticker} ({coin_id}):

Current Price: {_fmt(data.get('price_usd'), '$')}
Market Cap: {_fmt(data.get('market_cap_usd'), '$')}
24h Volume: {_fmt(data.get('volume_24h_usd'), '$')}
Price Change 24h: {_fmt(data.get('price_change_24h_pct'), suffix='%')}
Price Change 7d:  {_fmt(data.get('price_change_7d_pct'), suffix='%')}
Price Change 30d: {_fmt(data.get('price_change_30d_pct'), suffix='%')}
% Below ATH: {_fmt(data.get('ath_change_pct'), suffix='%')}

Assess momentum, volume health, and distance from ATH.
High volume + upward price trend = BULLISH. Falling price + shrinking volume = BEARISH.

{SIGNAL_SCHEMA}"""

    raw = _call_llm(prompt)
    res = parse_json(raw)

    log.info(f"[{ticker}] On-chain signal: {res.get('signal')} (conf={res.get('confidence')})")

    return {
        "agent_signals": [AgentSignal(
            agent="onchain",
            signal=res.get("signal", "NEUTRAL"),
            confidence=float(res.get("confidence", 0.0)),
            summary=res.get("summary", ""),
            raw_data=data,
        )],
        "error_log": [],
    }
