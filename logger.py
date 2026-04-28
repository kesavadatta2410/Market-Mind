"""
MarketMind — Structured Logging
Provides a consistent, timestamped logger for all agents and core modules.
"""

from __future__ import annotations

import logging
import sys
from typing import Optional


_FMT = "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s"
_DATE_FMT = "%Y-%m-%d %H:%M:%S"

_root_configured = False


def _configure_root() -> None:
    global _root_configured
    if _root_configured:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_FMT, datefmt=_DATE_FMT))
    root = logging.getLogger("marketmind")
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    root.propagate = False
    _root_configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced child logger under the 'marketmind' hierarchy."""
    _configure_root()
    return logging.getLogger(f"marketmind.{name}")
