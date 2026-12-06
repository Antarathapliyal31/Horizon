"""Step 10: the compliance agent: code checks, the two Haiku checks (faked) and retries."""
from __future__ import annotations

import pytest

from agent.compliance import (
    MAX_RETRIES, POLICY_SCHEMA, GROUNDING_SCHEMA, allowed_numbers, apply_swaps, check_answer,
    extract_numbers, number_issues, promise_issues, required_parts_issues,
)
from agent.compose import DISCLAIMER, TAX_DISCLAIMER, assemble
from agent.graph import FALLBACK_REPLY
from agent.llm import LLMError
from tests.test_advisor import ANSWER, FakeJudge, FakeLLM, plan, turn, write

POOL = allowed_numbers({"success_rate": 0.596, "balance_at_retirement": 1617491,
                        "money_runs_out_ages": [91, 85], "label": "Spend 10% less ($54,000 a year)"},
                       {"retirement_age": 60, "target_year": 2029},
                       [{"name": "Stock return", "value": "7.0% a year"}])   # tool assumptions


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

def test_extract_numbers_reads_money_percent_and_plain():
    got = [(n.value, n.kind) for n in extract_numbers(
        "About 59.6%, $1.6M at 60, 55k a year, 1,617,491 in 2050.")]
    assert got == [(59.6, "percent"), (1_600_000, "money"), (60, "plain"),
                   (55_000, "money"), (1_617_491, "plain"), (2050, "plain")]


def test_401k_is_not_a_number():
    assert extract_numbers("Use your 401(k) match") == []


@pytest.mark.parametrize("text", [
    "About a 59.6% chance.", "About a 60% chance.", "You'd have $1,617,491.",
    "You'd have about $1.6M.", "Roughly $1.62 million.", "Spend 10% less ($54,000).",
    "Riya could run short at 85.", "Retire at 60 and buy the house in 2029.",
    "It takes 2 years.",                                   # small counts are skipped
])
def test_numbers_from_the_results_pass_with_light_rounding(text):
    assert number_issues(text, POOL) == []


@pytest.mark.parametrize("text", [
    "About a 65% chance.",                                  # not 59.6
    "You'd have about $2M.",                                # too far from 1,617,491
    "That's about $4,500 a month.",                         # Sonnet did math
    "Retire at 62.",
])
def test_invented_or_calculated_numbers_are_caught(text):
    issues = number_issues(text, POOL)
    assert len(issues) == 1 and "isn't in the tool results" in issues[0]


# ---------------------------------------------------------------------------
# Word swaps and promise phrases
# ---------------------------------------------------------------------------

def test_single_words_are_swapped_keeping_capitals():
    text, swaps = apply_swaps("You'll definitely have enough. Guaranteed income helps.")
    assert text == "You'll likely have enough. Expected income helps."
    assert swaps == ["definitely -> likely", "Guaranteed -> Expected"]


@pytest.mark.parametrize("text", [
    "There is no guaranteed return.", "Returns are not guaranteed.", "Nothing is risk-free.",
    "It isn't risk-free.",
    "There's about a 59.6% chance the money lasts, so it's far from guaranteed.",  # eval bug
    "A good outcome is hardly guaranteed.",
])
def test_negations_are_left_alone(text):
    assert apply_swaps(text)[0] == text


@pytest.mark.parametrize("text", [
    "You will never run out of money.", "You won't run out.", "There's no way you'll fall short.",
    "You can't lose with this plan.", "It's 100% safe.",
])
def test_promise_phrases_need_a_rewrite(text):
    assert promise_issues(text)


# ---------------------------------------------------------------------------
# check_answer: pass / retry / fallback
# ---------------------------------------------------------------------------

ASSUMPTIONS = [{"name": "Stock return", "value": "7.0% a year", "label": "conservative"}]
TOOLS = ["monte_carlo"]


def _final(**over):
    """The final answer exactly as assemble builds it."""
    return assemble({**ANSWER, **over}, ASSUMPTIONS, TOOLS)


def _check(answer, judge, retries=0, tools=TOOLS):
    return check_answer(answer, judge=judge, retries_used=retries, question="on track?",
                        tool_view={"monte_carlo": {"success_rate": "59.6%"}}, notes=[],
                        risk_tolerance="conservative", number_pool=POOL, tools_ran=tools,
                        assumptions=ASSUMPTIONS)


def test_clean_answer_passes_and_both_haiku_checks_run():
    judge = FakeJudge()
    r = _check(_final(), judge)
    assert r.decision == "pass" and r.issues == []
    assert {id(c["schema"]) for c in judge.calls} == {id(GROUNDING_SCHEMA), id(POLICY_SCHEMA)}
    grounding = next(c for c in judge.calls if c["schema"] is GROUNDING_SCHEMA)
    assert "<tool_results>" in grounding["content"] and "<answer>" in grounding["content"]
    policy = next(c for c in judge.calls if c["schema"] is POLICY_SCHEMA)
    assert "<risk_tolerance>conservative</risk_tolerance>" in policy["content"]
    assert "<tool_results>" not in policy["content"]          # policy doesn't need them


def test_haiku_sees_the_whole_final_answer():
    judge = FakeJudge()
    _check(_final(), judge)
    for call in judge.calls:
        assert "**Assumptions**" in call["content"] and DISCLAIMER in call["content"]


def test_grounding_check_gets_the_assumptions_as_evidence():
    judge = FakeJudge()
    _check(_final(), judge)
    grounding = next(c for c in judge.calls if c["schema"] is GROUNDING_SCHEMA)
    assert '<assumptions>[{"name": "Stock return", "value": "7.0% a year"' in grounding["content"]
    assert "never flag it" in grounding["system"]


# ---------------------------------------------------------------------------
# Required parts (added by code, checked here)
# ---------------------------------------------------------------------------

def test_required_parts_present():
    assert required_parts_issues(_final(), TOOLS, ASSUMPTIONS) == []


def test_missing_disclaimer_is_a_code_bug_so_fallback_not_retry():
    judge = FakeJudge()
    r = _check(_final().replace(DISCLAIMER, ""), judge)
    assert r.decision == "fallback" and "The disclaimer is missing." in r.issues
    assert judge.calls == []


def test_changed_assumption_is_caught():
    r = _check(_final().replace("7.0% a year", "9.0% a year"), FakeJudge())
    assert r.decision == "fallback"
    assert "The assumption 'Stock return' is missing or changed." in r.issues


def test_tax_disclaimer_required_when_tax_strategies_ran():
    text = assemble(ANSWER, ASSUMPTIONS, ["tax_strategies"])
    assert required_parts_issues(text, ["tax_strategies"], ASSUMPTIONS) == []
    without = text.replace(" " + TAX_DISCLAIMER, "")
    assert "The tax disclaimer is missing." in required_parts_issues(without, ["tax_strategies"],
                                                                      ASSUMPTIONS)


def test_no_tools_means_no_disclaimer_needed():
    assert required_parts_issues("Hi! How can I help?", [], []) == []


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------

def test_swaps_alone_still_pass():
    r = _check(_final(what_it_means="You'll definitely be fine at 59.6%."), FakeJudge())
    assert r.decision == "pass" and "You'll likely be fine at 59.6%." in r.answer
    assert r.swaps == ["definitely -> likely"]


def test_disclaimer_wording_is_not_swapped():
    r = _check(_final(), FakeJudge())
    assert DISCLAIMER in r.answer and r.swaps == []


def test_code_issue_skips_the_haiku_checks():
    judge = FakeJudge()
    r = _check(_final(direct_answer="About a 65% chance."), judge)
    assert r.decision == "retry" and judge.calls == []
    assert '"65%"' in r.feedback


def test_unsupported_claim_from_grounding_check_gives_feedback():
    judge = FakeJudge(grounding={"unsupported_claims": [{
        "quote": "Your house goal is on track", "problem": "cash_flow shows a shortage in 2029.",
        "fix": "Say the 2029 house purchase leads to a shortage."}], "answers_the_question": True})
    r = _check(_final(), judge)
    assert r.decision == "retry"
    assert 'Unsupported claim: "Your house goal is on track"' in r.feedback
    assert "shortage in 2029" in r.feedback


def test_policy_issues_each_get_a_label():
    item = {"quote": "x", "problem": "p.", "fix": "f."}
    judge = FakeJudge(policy={"promises": [item], "product_picks": [item],
                              "risk_mismatch": [item], "specific_tax_or_legal": [item]})
    r = _check(_final(), judge)
    for label in ("Promise", "Specific product", "Too risky", "Specific tax or legal"):
        assert label in r.feedback


def test_items_haiku_marks_as_fine_are_ignored():
    fine = {"quote": "about $136,277 in federal tax", "problem": "Estimate from the tool, "
            "presented as an estimate: no violation.", "fix": "None needed.", "is_problem": False}
    judge = FakeJudge(grounding={"unsupported_claims": [fine], "answers_the_question": True},
                      policy={"promises": [], "product_picks": [], "risk_mismatch": [],
                              "specific_tax_or_legal": [fine]})
    r = _check(_final(), judge)
    assert r.decision == "pass" and r.issues == []


def test_items_marked_as_problems_still_count():
    bad = {"quote": "you'll owe no tax", "problem": "Certain tax outcome.", "fix": "Drop it.",
           "is_problem": True}
    judge = FakeJudge(policy={"promises": [], "product_picks": [], "risk_mismatch": [],
                              "specific_tax_or_legal": [bad]})
    r = _check(_final(), judge)
    assert r.decision == "retry" and "Specific tax or legal" in r.feedback


def test_every_haiku_item_must_say_whether_it_is_a_problem():
    for schema in (GROUNDING_SCHEMA, POLICY_SCHEMA):
        for prop in schema["properties"].values():
            if prop.get("type") == "array":
                assert "is_problem" in prop["items"]["required"]


def test_writer_and_grounding_check_share_one_units_rule():
    from agent.compliance import GROUNDING_SYSTEM
    from agent.compose import COMPOSE_SYSTEM, MONEY_UNITS_RULE
    assert MONEY_UNITS_RULE in COMPOSE_SYSTEM and MONEY_UNITS_RULE in GROUNDING_SYSTEM
    assert "{units}" not in COMPOSE_SYSTEM and "{units}" not in GROUNDING_SYSTEM


def test_tax_rule_allows_estimates_but_not_certain_outcomes():
    from agent.compliance import POLICY_SYSTEM
    assert "ESTIMATES from the plan's projections" in POLICY_SYSTEM
    assert "CERTAIN statement" in POLICY_SYSTEM and "{only_real}" not in POLICY_SYSTEM


def test_after_max_retries_it_falls_back():
    r = _check(_final(direct_answer="About a 65% chance."), FakeJudge(), retries=MAX_RETRIES)
    assert r.decision == "fallback"


def test_haiku_failure_fails_closed():
    r = _check(_final(), FakeJudge(error=LLMError("timeout")))
    assert r.decision == "fallback" and r.error == "timeout"


# ---------------------------------------------------------------------------
# In the graph
# ---------------------------------------------------------------------------

def test_retry_sends_feedback_and_only_allows_writing():
    llm = FakeLLM(plan(["monte_carlo"]), write(direct_answer="About a 93% chance."), write())
    out, _ = turn(llm, "are we on track?")
    assert out["answer"].startswith("Here's what I found.")
    assert [c["decision"] for c in out["compliance"]] == ["retry", "pass"]
    retry_call = llm.calls[2]
    assert "rejected by the compliance check" in retry_call["content"] and '"93%"' in retry_call["content"]
    assert retry_call["schema"]["properties"]["action"]["enum"] == ["write_answer"]
    assert out["llm_calls"] == 3


def test_tools_are_not_rerun_on_a_retry():
    llm = FakeLLM(plan(["monte_carlo"]), write(direct_answer="About a 93% chance."), write())
    out, _ = turn(llm, "are we on track?")
    assert set(out["tool_results"]) == {"retirement_projection", "monte_carlo", "levers"}


def test_still_wrong_after_two_retries_gives_the_fallback():
    bad = write(direct_answer="About a 93% chance.")
    llm = FakeLLM(plan(["monte_carlo"]), bad, bad, bad)
    out, store = turn(llm, "are we on track?")
    assert out["answer"] == FALLBACK_REPLY
    assert [c["decision"] for c in out["compliance"]] == ["retry", "retry", "fallback"]
    assert store.saved[-1][3] == FALLBACK_REPLY


def test_swapped_words_reach_the_user():
    llm = FakeLLM(plan(["monte_carlo"]),
                  write(direct_answer="You'll definitely have about a 59.6% chance."))
    out, _ = turn(llm, "are we on track?")
    assert out["answer"].startswith("You'll likely have about a 59.6% chance.")
    assert out["compliance"][0]["swaps"] == ["definitely -> likely"]
    assert DISCLAIMER in out["answer"]


def test_no_compliance_checker_means_no_answer():
    from agent.graph import Deps, run_turn
    from tests.test_advisor import Store, _classify
    store = Store()
    deps = Deps(call_llm=FakeLLM(plan(), write()), load_stored=store.load,
                load_history=store.load_history, classify=_classify(), current_year=2026)
    assert run_turn(deps, "u", "t", "hello")["answer"] == FALLBACK_REPLY


def test_code_written_answers_skip_compliance():
    llm = FakeLLM(plan(ask=True))
    judge = FakeJudge()
    out, _ = turn(llm, "I make $200K now", judge=judge)
    assert out["compliance"] == [] and judge.calls == []
