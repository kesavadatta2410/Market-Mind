"""
MarketMind — Sentiment Agent

Fetches recent news headlines via NewsAPI, deduplicates them,
and asks the LLM to produce a market sentiment signal.
"""

from __future__ import annotations

from typing import Any, Dict, List

from agents import SIGNAL_SCHEMA, llm, llm_retry, parse_json
from config import NEWS_API_KEY
from logger import get_logger
from state import AgentSignal, MarketState

log = get_logger("sentiment_agent")


def _fetch_headlines(ticker: str, count: int = 15) -> List[str]:
    """Fetch and deduplicate headlines. Returns empty list on any failure."""
    if not NEWS_API_KEY:
        log.warning("NEWS_API_KEY not set — skipping live sentiment fetch")
        return []

    try:
        from newsapi import NewsApiClient
        client = NewsApiClient(api_key=NEWS_API_KEY)
        resp = client.get_everything(
            q=ticker,
            language="en",
            sort_by="publishedAt",
            page_size=count,
        )
        articles = resp.get("articles", [])
        seen: set[str] = set()
        unique: List[str] = []
        for a in articles:
            title = (a.get("title") or "").strip()
            if title and title not in seen and title != "[Removed]":
                seen.add(title)
                source = a.get("source", {}).get("name", "")
                unique.append(f"[{source}] {title}" if source else title)
        return unique
    except Exception as exc:
        log.warning(f"NewsAPI fetch failed: {exc}")
        return []


@llm_retry
def _call_llm(prompt: str) -> str:
    return llm.invoke(prompt).content


def sentiment_agent(state: MarketState) -> Dict[str, Any]:
    ticker = state["ticker"].upper()
    log.info(f"[{ticker}] Running sentiment analysis")

    headlines = _fetch_headlines(ticker)

    if not headlines:
        log.warning(f"[{ticker}] No headlines available — returning NEUTRAL sentiment")
        return {
            "agent_signals": [AgentSignal(
                agent="sentiment",
                signal="NEUTRAL",
                confidence=0.3,
                summary="No news data available. NewsAPI key may be missing or quota exceeded.",
                raw_data={"article_count": 0, "source_count": 0},
            )],
            "error_log": [],
        }

    headline_block = "\n".join(f"  • {h}" for h in headlines)
    sources = len(set(h.split("]")[0].lstrip("[") for h in headlines if h.startswith("[")))

    prompt = f"""You are a professional financial news analyst. Assess market sentiment for {ticker}
based on the following {len(headlines)} recent headlines:

{headline_block}

Consider the overall tone, urgency, and relevance to {ticker}'s stock/crypto price.
Higher article count with consistent tone = higher confidence.

{SIGNAL_SCHEMA}"""

    raw = _call_llm(prompt)
    res = parse_json(raw)

    log.info(f"[{ticker}] Sentiment signal: {res.get('signal')} (conf={res.get('confidence')})")

    return {
        "agent_signals": [AgentSignal(
            agent="sentiment",
            signal=res.get("signal", "NEUTRAL"),
            confidence=float(res.get("confidence", 0.0)),
            summary=res.get("summary", ""),
            raw_data={
                "article_count": len(headlines),
                "source_count": sources,
                "sample_headlines": headlines[:3],
            },
        )],
        "error_log": [],
    }
