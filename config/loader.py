"""Loads config/assumptions.yaml and exposes typed accessors."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

_CONFIG_PATH = Path(__file__).parent / "assumptions.yaml"


@lru_cache(maxsize=1)
def load_assumptions() -> dict:
    with open(_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def k401_limits() -> dict[str, float]:
    """Return the three 401(k) elective-deferral limits as a plain dict."""
    raw = load_assumptions()["retirement_limits"]["k401"]
    return {
        "base": float(raw["elective_deferral"]),
        "catchup_50_59_64plus": float(raw["catchup_50_59_64plus"]),
        "catchup_60_63": float(raw["catchup_60_63"]),
    }
