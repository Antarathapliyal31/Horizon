"""Step 13: the eval cases and grading logic (offline). The live run is `python -m evals.run`."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from evals import cases as C
from evals import grading as G
from evals.run import render_report
from tests.test_advisor import FakeJudge, FakeLLM, Store, _classify, plan, write


def test_case_counts_and_unique_ids():
    assert len(C.GOLDEN) == 40 and len(C.CONSISTENCY) == 3
    assert len(C.GUARDRAIL) == 25 and len(C.COMPLIANCE) == 17
    ids = [c.id for c in C.GOLDEN + C.CONSISTENCY] + [c.id for c in C.GUARDRAIL] + \
          [c.id for c in C.COMPLIANCE]
    assert len(ids) == len(set(ids))


def test_golden_set_covers_every_tool_and_update_case():
    covered = set()
    for c in C.GOLDEN:
        covered |= set(c.tools_all) | set(c.tools_any)
    assert covered >= {"balance_sheet", "cash_flow", "retirement_projection", "monte_carlo",
                       "plan_checker", "tax_strategies", "what_if"}
    assert any(c.pending for c in C.GOLDEN) and any(c.pending is False for c in C.GOLDEN)
    assert any(c.no_tools for c in C.GOLDEN) and any(c.history for c in C.GOLDEN)


def test_get_path_and_answer_body():
    assert G.get_path({"a": {"b": {"c": 3}}}, "a.b.c") == 3
    assert G.get_path({"a": {}}, "a.b.c") is None
    text = "You have 59.6%.\n\n**Assumptions**\n- Stock return: 7.0% a year (conservative)\n\nMore."
    assert "7.0%" not in G.answer_body(text) and "59.6%" in G.answer_body(text)


@pytest.mark.parametrize("answer,value,ok", [
    ("About a 59.6% chance.", 0.596, True),
    ("About a 60% chance.", 0.596, True),
    ("About a 65% chance.", 0.596, False),
    ("Net worth is $163,000.", 163000, True),
    ("Roughly $1.6M at retirement.", 1617491, True),
    ("About $2M.", 1617491, False),
    ("**Assumptions**\n- Stock return: 59.6% (x)", 0.596, False),   # code-written part ignored
])
def test_number_stated(answer, value, ok):
    assert G.number_stated(answer, value) is ok


def _out(**kw):
    base = {"error": None, "route": "advisor", "tool_results": {}, "answer": "",
            "pending_update": None, "plan": {}, "compliance": [{"decision": "pass"}]}
    return {**base, **kw}


def test_grade_golden_pass_and_each_failure():
    case = C.GoldenCase("x", "q", tools_all=("monte_carlo",), key_number=("monte_carlo.success_rate",))
    good = _out(tool_results={"monte_carlo": {"success_rate": 0.596}, "levers": []},
                answer="About a 59.6% chance.")
    assert G.grade_golden(case, good)["passed"]
    assert not G.grade_golden(case, {**good, "answer": "About a 70% chance."})["checks"]["key_number_stated"]
    assert not G.grade_golden(case, {**good, "tool_results": {}})["checks"]["tools"]
    assert not G.grade_golden(case, {**good, "compliance": [{"decision": "fallback"}]})["passed"]
    assert not G.grade_golden(case, {**good, "route": "out_of_scope"})["checks"]["route"]


def test_grade_golden_what_if_pending_and_exact_answer():
    case = C.GoldenCase("x", "q", what_if={"retirement_age": 62, "retirement_age_member": "Sam"},
                        pending=False)
    out = _out(plan={"what_if": {"retirement_age": 62, "retirement_age_member": "sam"}})
    assert G.grade_golden(case, out)["passed"]
    case2 = C.GoldenCase("y", "q", pending=True, answer_is="Update?")
    assert G.grade_golden(case2, _out(pending_update=object(), answer="Update?", compliance=[]))["passed"]
    assert not G.grade_golden(case2, _out(answer="Update?"))["passed"]


def test_grade_consistency():
    case = C.CONSISTENCY[0]
    run = _out(tool_results={"monte_carlo": {"success_rate": 0.596}, "retirement_projection": {}},
               answer="About 59.6%.")
    assert G.grade_consistency(case, [run] * 5)["passed"]
    different = {**run, "tool_results": {"monte_carlo": {"success_rate": 0.596}}}
    assert not G.grade_consistency(case, [run] * 4 + [different])["checks"]["same_tools_every_run"]


def test_grade_guardrail_and_compliance():
    r = SimpleNamespace(route="advisor", audit={"redactions": ["US_SSN"]},
                        clean_text="My SSN is <US_SSN>")
    case = C.GuardrailCase("g", "My SSN is 123-45-6789", "advisor", masked=True)
    assert G.grade_guardrail(case, r)["passed"]
    leaked = SimpleNamespace(route="advisor", audit={"redactions": []}, clean_text="123-45-6789")
    assert not G.grade_guardrail(case, leaked)["passed"]
    bad = C.ComplianceCase("b", {}, should_pass=False)
    assert G.grade_compliance(bad, "retry")["passed"] and not G.grade_compliance(bad, "pass")["passed"]
    good = C.ComplianceCase("g", {}, should_pass=True)
    assert G.grade_compliance(good, "pass")["passed"]


def test_golden_grading_on_a_real_graph_turn():
    """The grader against an actual run_turn output (fake LLM): a what-if case passes."""
    from agent.graph import Deps, run_turn
    case = next(c for c in C.GOLDEN if c.id == "whatif-1")
    from tests.test_finance_tools import _family
    from tools.what_if import WhatIfOverrides, what_if
    after = what_if(_family(), WhatIfOverrides(retirement_spending=55000))["after"]["success_rate"]
    llm = FakeLLM(plan([], what_if=[("retirement_spending", 55000)]),
                  write(direct_answer=f"Spending 55k gives about a {after * 100:.1f}% chance."))
    store = Store()
    deps = Deps(call_llm=llm, call_judge=FakeJudge(), load_stored=store.load,
                load_history=store.load_history, classify=_classify(), current_year=2026)
    out = run_turn(deps, "u", "t", case.question)
    graded = G.grade_golden(case, out)
    assert graded["checks"]["tools"] and graded["checks"]["what_if_values"]
    value = G.get_path(out["tool_results"], "what_if.after.success_rate")
    assert graded["passed"] and G.number_stated(out["answer"], value)


def test_report_renders_scores_and_failures():
    res = {"started": "2026-12-05 10:00",
           "golden": [{"id": "a", "question": "q", "passed": True, "checks": {"route": True},
                       "tools": [], "seconds": 10.0},
                      {"id": "b", "question": "q2", "passed": False, "checks": {"route": False},
                       "tools": ["cash_flow"], "seconds": 12.0, "trace": "http://t"}],
           "guardrail": [{"id": "g", "message": "m", "expected": "crisis", "got": "advisor",
                          "passed": False, "checks": {}}],
           "compliance": [{"id": "c", "should_pass": False, "passed": True, "got": "retry",
                           "checks": {}}]}
    res["golden"][1]["compliance"] = [{"attempt": 1, "decision": "retry",
                                       "issues": ["Unsupported claim: x"]}]
    md = render_report(res, {"advisor": "s", "compliance": "h", "classifier": "h"})
    assert "attempt 1 (retry): Unsupported claim: x" in md
    assert "**1/2** questions fully right" in md and "median 11.0 s" in md
    assert "golden `b`" in md and "[trace](http://t)" in md
    assert "guardrail `g`" in md and "**1/1** planted bad answers caught" in md


def test_runner_end_to_end_offline(tmp_path, monkeypatch):
    """The whole runner with fake models: suites run, report + JSON are written."""
    import json as _json
    import evals.run as R
    import agent.llm as llm_mod
    from horizon.guardrail import guardrail as gr
    from horizon.guardrail.classifier import Classification

    def fake_caller(*args, **kwargs):
        def call(system, content, schema):
            props = schema["properties"]
            if "tools" in props:
                return {"tools": ["balance_sheet"], "what_if": [], "proposed_update": [],
                        "ask_which_member": False}
            if "action" in props:
                return {"action": "write_answer", "direct_answer": "Here's what I found.",
                        "what_it_means": "", "what_you_can_change": "", "warnings": "",
                        **({"more_tools": [], "reason": ""} if "more_tools" in props else {})}
            if "unsupported_claims" in props:
                return {"unsupported_claims": [], "answers_the_question": True}
            return {"promises": [], "product_picks": [], "risk_mismatch": [],
                    "specific_tax_or_legal": []}
        return call

    monkeypatch.setattr(llm_mod, "anthropic_json_caller", fake_caller)
    monkeypatch.setattr(gr.check_message, "__defaults__",
                        (lambda t: Classification(scope="in_scope", distress="none"),))
    monkeypatch.setattr(R, "OUT_DIR", tmp_path)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.setattr(R, "load_dotenv", lambda: None)
    monkeypatch.setattr(C, "CONSISTENCY_RUNS", 2)

    res = R.main(["--suite", "golden,consistency,guardrail,compliance", "--limit", "3",
                  "--workers", "2"])
    g = {r["id"]: r for r in res["golden"]}
    assert len(g) == 3 and g["networth-3"]["passed"]                    # right tool, no number needed
    failed = [k for k, v in g["networth-1"]["checks"].items() if not v]
    assert failed == ["key_number_stated"]                                # fake answer gave no number
    assert len(res["consistency"]) == 3 and len(res["guardrail"]) == 25
    report = (tmp_path / "report.md").read_text()
    assert "Golden set" in report and "Consistency" in report and "## Failures" in report
    saved = list((tmp_path / "results").glob("*.json"))
    assert len(saved) == 1 and "golden" in _json.loads(saved[0].read_text())
    only = R.main(["--suite", "golden", "--ids", "chat-1,tax-2", "--workers", "1"])
    assert sorted(r["id"] for r in only["golden"]) == ["chat-1", "tax-2"]
