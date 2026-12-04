"""
horizon/intake/parsing.py — small text checks used by chat profile updates.

The wizard uses typed boxes, so it never parses free text. Chat updates still
need two checks (rule 3: overrides must appear in the user's message):
  - value_mentioned(): did the user actually say this number? ("$200K" -> 200000)
  - parse_choice():    did the user actually say sell / hold / buy more?
"""
from __future__ import annotations

import re
from typing import Optional

_NUMBER = re.compile(
    r"(?<![\w.])\$?\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(k|m|mm|million|thousand|grand)?\b",
    re.IGNORECASE,
)
_MULT = {"k": 1e3, "thousand": 1e3, "grand": 1e3, "m": 1e6, "mm": 1e6, "million": 1e6}

RISK_KEYWORDS = {
    "sell": "conservative", "conservative": "conservative",
    "hold": "balanced", "stay": "balanced", "balanced": "balanced",
    "buy": "aggressive", "buy more": "aggressive", "aggressive": "aggressive",
}


def money_values_in(text: str) -> list[float]:
    """All money-like numbers in a message."""
    values = []
    for num, suffix in _NUMBER.findall(text or ""):
        value = float(num.replace(",", ""))
        if suffix:
            value *= _MULT[suffix.lower()]
        values.append(value)
    return values


def parse_choice(text: str, keywords: dict[str, str]) -> Optional[str]:
    """keywords: {keyword: value}. Longest keyword wins ('buy more' beats 'buy')."""
    t = (text or "").lower()
    for kw in sorted(keywords, key=len, reverse=True):
        if re.search(rf"\b{re.escape(kw)}\b", t):
            return keywords[kw]
    return None


def value_mentioned(message: str, value: float, tolerance: float = 0.5) -> bool:
    """True if `value` (a number) appears in the user's own message."""
    return any(abs(v - value) <= tolerance for v in money_values_in(message))
