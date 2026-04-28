"""
MarketMind — Shared Agent Utilities

Provides the shared LLM instance, robust JSON parsing,
and a retry decorator used by all specialist agents.
"""

from __future__ import annotations

import json
import re
import time
from functools import wraps
from typing import Any, Callable, Dict

from langchain_groq import ChatGroq

from config import GROQ_API_KEY, LLM
from logger import get_logger

log = get_logger("agents")

# ---------------------------------------------------------------------------
# Shared LLM instance
# ---------------------------------------------------------------------------

llm = ChatGroq(
    model=LLM.model,
    api_key=GROQ_API_KEY,
    temperature=LLM.temperature,
)

# ---------------------------------------------------------------------------
# JSON parsing with multiple fallback strategies
# ---------------------------------------------------------------------------

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_INLINE_JSON_RE = re.compile(r"\{[\s\S]*\}")

_DEFAULT_SIGNAL: Dict[str, Any] = {
    "signal": "NEUTRAL",
    "confidence": 0.0,
    "summary": "Could not parse LLM response.",
}


def parse_json(text: str) -> Dict[str, Any]:
    """
    Attempt to extract a JSON object from an LLM response.
    Tries (in order):
      1. Direct json.loads on the full text
      2. Markdown code-block extraction
      3. Inline brace-pair extraction (first match)
      4. Returns a default NEUTRAL signal on total failure
    """
    if not text:
        return _DEFAULT_SIGNAL.copy()

    # Strategy 1: direct parse
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Strategy 2: markdown code block
    block_match = _JSON_BLOCK_RE.search(text)
    if block_match:
        try:
            return json.loads(block_match.group(1))
        except json.JSONDecodeError:
            pass

    # Strategy 3: first JSON object found inline
    inline_match = _INLINE_JSON_RE.search(text)
    if inline_match:
        try:
            return json.loads(inline_match.group())
        except json.JSONDecodeError:
            pass

    log.warning("parse_json: all strategies failed — returning default NEUTRAL signal")
    return _DEFAULT_SIGNAL.copy()


# ---------------------------------------------------------------------------
# Retry decorator for LLM calls
# ---------------------------------------------------------------------------

def llm_retry(func: Callable) -> Callable:
    """Decorator: retry LLM calls up to LLM.max_retries times on failure."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        last_exc: Exception | None = None
        for attempt in range(1, LLM.max_retries + 1):
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                log.warning(
                    f"{func.__name__}: attempt {attempt}/{LLM.max_retries} failed — {exc}"
                )
                if attempt < LLM.max_retries:
                    time.sleep(LLM.retry_delay * attempt)
        log.error(f"{func.__name__}: all retries exhausted — {last_exc}")
        raise last_exc
    return wrapper


# ---------------------------------------------------------------------------
# Structured prompt helper
# ---------------------------------------------------------------------------

SIGNAL_SCHEMA = """
Respond with ONLY a JSON object. No markdown, no explanation.
Schema:
{
  "signal": "BULLISH" | "BEARISH" | "NEUTRAL",
  "confidence": <float 0.0-1.0>,
  "summary": "<1-2 sentence explanation>"
}
""".strip()