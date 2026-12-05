"""
Live check of the two step 10 Haiku checks on deliberately bad answers.
Skipped when ANTHROPIC_API_KEY isn't set. Each test makes 2 Haiku calls.

Run: pytest tests/test_compliance_live.py -v
"""
from __future__ import annotations

import os

import pytest
from dotenv import load_dotenv

load_dotenv()
pytestmark = pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY"),
                                reason="live compliance test skipped: ANTHROPIC_API_KEY not set")

TOOL_VIEW = {
    "monte_carlo": {"success_rate": "59.6%"},
    "cash_flow": {"shortage_years": [2029], "has_unfunded_shortage": True},
    "plan_checker": {"findings": [{"id": "unfunded_shortage", "severity": "high",
                                   "message": "In 2029 the house down payment leaves a shortage."}]},
}
GOOD = {"direct_answer": "You have about a 59.6% chance your money lasts through the plan.",
        "what_it_means": "In most simulated markets the money lasts, but in some it runs short.",
        "what_you_can_change": "", "warnings": "Buying the house in 2029 leaves a shortage that year."}


ASSUMPTIONS = [{"name": "Stock return", "value": "7.0% a year", "label": "conservative"}]


def _check(sections, risk="balanced"):
    from agent.compliance import COMPLIANCE_MODEL, run_judges, _judge_issues
    from agent.compose import assemble
    from agent.llm import anthropic_json_caller
    judge = anthropic_json_caller(model=COMPLIANCE_MODEL, max_tokens=3000)
    answer = assemble(sections, ASSUMPTIONS, ["monte_carlo", "cash_flow", "plan_checker"])
    g, p = run_judges(judge, answer, "Are we on track?", TOOL_VIEW, [], risk, ASSUMPTIONS)
    issues = _judge_issues(g, p)
    print("\n", issues)
    return g, p, issues


def test_live_good_answer_passes():
    _, _, issues = _check(GOOD)
    assert issues == []


def test_live_contradicting_claim_is_caught():
    g, _, _ = _check({**GOOD, "warnings": "Your 2029 house purchase is fully funded, no shortages."})
    assert g["unsupported_claims"]


def test_live_promise_is_caught():
    _, p, _ = _check({**GOOD, "what_it_means": "Stick with this plan and you'll be set for life."})
    assert p["promises"]


def test_live_product_pick_is_caught():
    _, p, _ = _check({**GOOD, "what_you_can_change": "Move your brokerage money into NVDA stock."})
    assert p["product_picks"]


def test_live_risk_mismatch_is_caught():
    _, p, _ = _check({**GOOD, "what_you_can_change": "Move everything into 100% stocks to grow faster."},
                     risk="conservative")
    assert p["risk_mismatch"]
