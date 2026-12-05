"""
horizon/observability/audit.py — builds the one audit_log row for one chat turn.

One row per turn, for EVERY route (advisor, crisis, hardship, out of scope,
update confirmation, fallback); only empty messages are skipped. Everything
stored is masked text or numbers, never the original message.

  question            masked text from the guardrail
  guardrail_result    JSON: route, redaction types, classification, errors (no text)
  tools_called        [{name, inputs, outputs}] with SUMMARY outputs: the big
                      year-by-year arrays are left out; they can be recreated from
                      the seed + assumptions_version + profile
  compliance_decision the last decision (pass / retry / fallback), None if not checked
  compliance_feedback JSON list, one entry per attempt (decision, issues, swaps, error),
                      so you can see "attempt 1 failed for X, attempt 2 passed"
  retries, final_answer, seed, assumptions_version, model, langfuse_trace_id
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from typing import Optional

from config.loader import _CONFIG_PATH, load_assumptions

_BIG_KEYS = {"yearly_balances", "fan_chart", "years", "assumptions"}


@lru_cache(maxsize=1)
def assumptions_version() -> str:
    """First 12 hex characters of the SHA-256 of config/assumptions.yaml.
    Any edit to the config gives a new version."""
    return hashlib.sha256(_CONFIG_PATH.read_bytes()).hexdigest()[:12]


def _summary(obj):
    if isinstance(obj, dict):
        return {k: _summary(v) for k, v in obj.items() if k not in _BIG_KEYS}
    if isinstance(obj, list):
        return [_summary(v) for v in obj]
    return obj


def tools_called(tool_results: dict, start_year: int, overrides=None) -> list[dict]:
    out = []
    for name, result in tool_results.items():
        inputs: dict = {"start_year": start_year}
        if name == "what_if" and overrides is not None:
            inputs["overrides"] = overrides.model_dump(exclude_none=True)
        out.append({"name": name, "inputs": inputs, "outputs": _summary(result)})
    return out


def build_audit_entry(state: dict, *, models: dict, trace_id: Optional[str],
                      start_year: int) -> dict:
    compliance = state.get("compliance") or []
    return {
        "thread_id": state.get("thread_id"),
        "question": state.get("clean_text") or None,
        "guardrail_result": json.dumps({**(state.get("guardrail_audit") or {}),
                                        "final_route": state.get("route")}),
        "tools_called": tools_called(state.get("tool_results") or {}, start_year,
                                     state.get("overrides")),
        "compliance_decision": compliance[-1]["decision"] if compliance else None,
        "compliance_feedback": json.dumps(compliance) if compliance else None,
        "retries": state.get("retries", 0),
        "final_answer": state.get("answer"),
        "seed": int(load_assumptions()["monte_carlo"]["seed"]),
        "assumptions_version": assumptions_version(),
        "model": json.dumps(models),
        "langfuse_trace_id": trace_id,
    }
