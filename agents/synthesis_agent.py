"""
MarketMind — Synthesis Agent

Aggregates all agent signals using confidence-weighted scoring
and generates a coherent investment thesis via LLM.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict

from agents import llm, llm_retry, parse_json
from logger import get_logger
from state import MarketState

log = get_logger("synthesis_agent")

# Agent weight multipliers — price and risk carry slightly more weight
_AGENT_WEIGHTS: Dict[str, float] = {
    "price": 1.3,
    "sentiment": 1.0,
    "onchain": 1.1,
    "macro": 1.0,
    "risk": 1.2,
}

_SIGNAL_SCORE: Dict[str, int] = {
    "BULLISH": 1,
    "NEUTRAL": 0,
    "BEARISH": -1,
}


@llm_retry
def _call_llm(prompt: str) -> str:
    return llm.invoke(prompt).content


def synthesis_agent(state: MarketState) -> Dict[str, Any]:
    ticker = state["ticker"].upper()
    signals = state.get("agent_signals", [])

    log.info(f"[{ticker}] Synthesising {len(signals)} agent signals")

    if not signals:
        return {
            "final_verdict": "HOLD",
            "final_confidence": 0.0,
            "reasoning": "No agent signals available.",
            "signal_breakdown": {},
            "analysis_timestamp": datetime.now(timezone.utc).isoformat(),
        }

    # --- Weighted scoring ---
    weighted_score = 0.0
    total_weight = 0.0
    weighted_confidence = 0.0
    breakdown: Dict[str, Any] = {}

    for sig in signals:
        agent = sig["agent"]
        signal = sig["signal"].upper()
        conf = float(sig.get("confidence", 0.5))
        weight = _AGENT_WEIGHTS.get(agent, 1.0)

        score_val = _SIGNAL_SCORE.get(signal, 0)
        weighted_score += score_val * conf * weight
        weighted_confidence += conf * weight
        total_weight += weight

        breakdown[agent] = {
            "signal": signal,
            "confidence": conf,
            "summary": sig.get("summary", ""),
            "weight": weight,
            "contribution": round(score_val * conf * weight, 3),
        }

    avg_confidence = round(weighted_confidence / total_weight, 3) if total_weight else 0.0
    normalized_score = round(weighted_score / total_weight, 3) if total_weight else 0.0

    if normalized_score > 0.1:
        verdict = "BUY"
    elif normalized_score < -0.1:
        verdict = "SELL"
    else:
        verdict = "HOLD"

    # --- LLM-powered reasoning ---
    signal_lines = "\n".join(
        f"  • {v['signal']:8s} (conf={v['confidence']:.2f}, weight={v['weight']}) — {k.upper()}: {v['summary']}"
        for k, v in breakdown.items()
    )

    prompt = f"""You are a senior portfolio manager writing an investment summary for {ticker}.

Agent signals collected:
{signal_lines}

Weighted composite score: {normalized_score:+.3f} (range -1 to +1)
Average confidence:       {avg_confidence:.2f}
Final verdict:            {verdict}

Write a professional 3–4 sentence investment thesis explaining the verdict.
Be specific about which signals drove the decision and what risks remain.
Write in plain English. Do not use JSON. Do not use bullet points."""

    try:
        reasoning = _call_llm(prompt).strip()
    except Exception as exc:
        log.warning(f"Synthesis LLM call failed: {exc}")
        bullish = sum(1 for s in signals if s["signal"] == "BULLISH")
        bearish = sum(1 for s in signals if s["signal"] == "BEARISH")
        reasoning = (
            f"{verdict} signal based on {bullish} bullish and {bearish} bearish agent signals "
            f"with weighted confidence of {avg_confidence:.0%}."
        )

    log.info(f"[{ticker}] Final verdict: {verdict} | Score: {normalized_score:+.3f} | Conf: {avg_confidence:.2f}")

    return {
        "final_verdict": verdict,
        "final_confidence": avg_confidence,
        "reasoning": reasoning,
        "signal_breakdown": breakdown,
        "analysis_timestamp": datetime.now(timezone.utc).isoformat(),
        "error_log": [],
    }
