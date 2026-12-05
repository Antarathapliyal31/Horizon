"""
Live check of the step 9 advisor with the real Sonnet and Haiku, on the demo
family from the finance tests (no database: profile and history are faked).
Skipped when ANTHROPIC_API_KEY isn't set. Each test makes 2-4 API calls.

Run: pytest tests/test_advisor_live.py -v -s      (-s prints the answers)
"""
from __future__ import annotations

import os

import pytest
from dotenv import load_dotenv

load_dotenv()
pytestmark = pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY"),
                                reason="live advisor test skipped: ANTHROPIC_API_KEY not set")

UID = "e7e2e1f3-eb3c-4f66-bfac-ac059dfa4473"


def _turn(message, history=None, single=False):
    from agent.graph import Deps, run_turn
    from agent.llm import anthropic_json_caller
    from tests.test_finance_tools import _family, _k401_household
    profile = _k401_household(risk_tolerance="balanced") if single else _family()
    stored = profile.model_dump(mode="json")
    from agent.compliance import COMPLIANCE_MODEL
    deps = Deps(call_llm=anthropic_json_caller(),
                call_judge=anthropic_json_caller(model=COMPLIANCE_MODEL, max_tokens=3000),
                load_stored=lambda uid: stored,
                load_history=lambda uid, tid, n: history or [], current_year=2026)
    out = run_turn(deps, UID, "live-thread", message)
    print(f"\n--- {message}\nplan: {out['plan']}\nnotes: {out['notes']}\n"
          f"compliance: {out['compliance']}\n{out['answer']}")
    assert out["error"] is None, out["error"]
    return out


def test_live_how_long_will_money_last():
    out = _turn("How long will our money last if we spend 60k a year in retirement?")
    assert "monte_carlo" in out["tool_results"]
    assert "**Assumptions**" in out["answer"]


def test_live_net_worth():
    out = _turn("What's our net worth right now?")
    assert "balance_sheet" in out["tool_results"]


def test_live_what_if_follow_up():
    history = [{"role": "user", "content": "How long will our money last at 60k a year?"},
               {"role": "assistant", "content": "You have about a 59.6% chance..."}]
    out = _turn("What if we spend 55k instead?", history)
    assert out["tool_results"]["what_if"]["changes"][0]["to"] == 55000


def test_live_single_person_update_is_only_proposed():
    out = _turn("I got a raise, I make $200K now", single=True)
    assert out["pending_update"] is not None
    assert out["answer"] == "Update Alex's annual income from $185,000 to $200,000?"


def test_live_couple_is_asked_who_then_update_is_proposed():
    from agent.graph import CLARIFY_PREFIX
    first = _turn("I got a raise, I make $200K now")
    assert first["answer"] == CLARIFY_PREFIX + "Sam or Riya?"
    history = [{"role": "user", "content": "I got a raise, I make $200K now"},
               {"role": "assistant", "content": first["answer"]}]
    second = _turn("Sam's", history)
    assert second["pending_update"] is not None
    assert "Sam" in second["pending_update"].confirmation
