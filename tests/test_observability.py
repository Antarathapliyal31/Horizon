"""
Step 11: the audit log row and Langfuse tracing (no network).
Langfuse is tested with its real SDK and an in-memory exporter instead of its server.
"""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from agent.graph import FALLBACK_REPLY, Deps, run_turn
from agent.llm import anthropic_json_caller
from horizon.guardrail.classifier import Classification
from horizon.guardrail.responses import CRISIS_REPLY
from horizon.observability.audit import assumptions_version, build_audit_entry, tools_called
from tests.test_advisor import FakeJudge, FakeLLM, Store, plan, write
from tests.test_finance_tools import _family

UID = "e7e2e1f3-eb3c-4f66-bfac-ac059dfa4473"


def _turn(llm, message, judge=None, classify=None, write_audit=None, tracer=None, store=None):
    rows = []
    store = store or Store()
    deps = Deps(call_llm=llm, call_judge=judge or FakeJudge(), load_stored=store.load,
                load_history=store.load_history, save_message=store.save_message,
                classify=classify or (lambda t: Classification(scope="in_scope", distress="none")),
                write_audit=write_audit or (lambda uid, e: rows.append((uid, e))),
                tracer=tracer, models={"advisor": "sonnet-x", "compliance": "haiku-x"},
                current_year=2026)
    return run_turn(deps, UID, "thread-1", message), rows


# ---------------------------------------------------------------------------
# The audit row
# ---------------------------------------------------------------------------

def test_one_audit_row_per_turn_with_every_field():
    out, rows = _turn(FakeLLM(plan(["monte_carlo"]), write()), "are we on track?")
    assert len(rows) == 1
    uid, e = rows[0]
    assert uid == UID and e["thread_id"] == "thread-1"
    assert e["question"] == "are we on track?"
    assert json.loads(e["guardrail_result"])["final_route"] == "advisor"
    assert [t["name"] for t in e["tools_called"]] == ["retirement_projection", "monte_carlo",
                                                      "levers"]
    assert e["compliance_decision"] == "pass" and e["retries"] == 0
    assert e["final_answer"] == out["answer"]
    assert e["seed"] == 42
    assert re.fullmatch(r"[0-9a-f]{12}", e["assumptions_version"])
    assert json.loads(e["model"]) == {"advisor": "sonnet-x", "compliance": "haiku-x"}
    json.dumps(e)                                         # the whole row is JSON-safe


def test_tools_called_keeps_inputs_and_summary_outputs_only():
    out, rows = _turn(FakeLLM(plan(["monte_carlo", "cash_flow"]), write()), "on track?")
    tools = {t["name"]: t for t in rows[0][1]["tools_called"]}
    assert tools["monte_carlo"]["inputs"] == {"start_year": 2026}
    assert "success_rate" in tools["monte_carlo"]["outputs"]
    for t in tools.values():
        dumped = json.dumps(t["outputs"])
        assert "fan_chart" not in dumped and "yearly_balances" not in dumped
    assert "years" not in tools["cash_flow"]["outputs"]
    assert "shortage_years" in tools["cash_flow"]["outputs"]


def test_what_if_inputs_are_recorded():
    _, rows = _turn(FakeLLM(plan([], what_if=[("retirement_spending", 55000)]), write()),
                    "what if we spend 55k?")
    wi = next(t for t in rows[0][1]["tools_called"] if t["name"] == "what_if")
    assert wi["inputs"]["overrides"] == {"retirement_spending": 55000.0}


def test_compliance_feedback_is_a_json_list_one_entry_per_attempt():
    llm = FakeLLM(plan(["monte_carlo"]), write(direct_answer="About a 93% chance."), write())
    _, rows = _turn(llm, "on track?")
    e = rows[0][1]
    attempts = json.loads(e["compliance_feedback"])
    assert [a["attempt"] for a in attempts] == [1, 2]
    assert [a["decision"] for a in attempts] == ["retry", "pass"]
    assert '"93%"' in attempts[0]["issues"][0]
    assert e["compliance_decision"] == "pass" and e["retries"] == 1


def test_masked_text_only_never_the_account_number():
    _, rows = _turn(FakeLLM(plan(["balance_sheet"]), write()),
                    "my account number is 12345678901, net worth?")
    dumped = json.dumps(rows[0][1])
    assert "12345678901" not in dumped and "<US_BANK_NUMBER>" in rows[0][1]["question"]
    assert "US_BANK_NUMBER" in json.loads(rows[0][1]["guardrail_result"])["redactions"]


@pytest.mark.parametrize("message,classify,route", [
    ("I want to kill myself", None, "crisis"),
    ("should I buy Tesla?", lambda t: Classification(scope="out_of_scope",
                                                     out_of_scope_reason="individual_investment",
                                                     distress="none"), "out_of_scope"),
])
def test_guardrail_routes_get_an_audit_row_too(message, classify, route):
    out, rows = _turn(FakeLLM(), message, classify=classify)
    e = rows[0][1]
    assert json.loads(e["guardrail_result"])["final_route"] == route
    assert e["tools_called"] == [] and e["compliance_decision"] is None
    assert e["final_answer"] == out["answer"]


def test_update_confirmation_and_fallback_get_audit_rows():
    _, rows = _turn(FakeLLM(plan(update={"op": "set", "path": "members.Sam.annual_income",
                                         "value": 200000})), "Sam makes $200K now")
    assert rows[0][1]["final_answer"].startswith("Update Sam's annual income")
    bad = write(direct_answer="About a 93% chance.")
    out, rows = _turn(FakeLLM(plan(["monte_carlo"]), bad, bad, bad), "on track?")
    assert out["answer"] == FALLBACK_REPLY
    assert rows[0][1]["compliance_decision"] == "fallback"


def test_empty_message_gets_no_audit_row():
    _, rows = _turn(FakeLLM(), "   ")
    assert rows == []


def test_audit_failure_still_returns_the_answer():
    def broken(uid, entry):
        raise ConnectionError("db down")
    out, _ = _turn(FakeLLM(plan(["balance_sheet"]), write()), "net worth?", write_audit=broken)
    assert out["answer"].startswith("Here's what I found.")
    assert out["audit_error"] == "ConnectionError"


def test_assumptions_version_changes_with_the_config(tmp_path, monkeypatch):
    import horizon.observability.audit as audit
    v1 = assumptions_version()
    f = tmp_path / "a.yaml"
    f.write_text("returns: {}\n")
    monkeypatch.setattr(audit, "_CONFIG_PATH", f)
    audit.assumptions_version.cache_clear()
    try:
        assert audit.assumptions_version() != v1
    finally:
        audit.assumptions_version.cache_clear()


# ---------------------------------------------------------------------------
# Langfuse: one trace per turn (real SDK, in-memory exporter, no network)
# ---------------------------------------------------------------------------

class _FakeAnthropic:
    """Answers each structured-output request according to its schema."""
    def __init__(self):
        self.messages = self

    def create(self, **kw):
        props = kw["extra_body"]["output_config"]["format"]["schema"]["properties"]
        if "tools" in props:
            data = {"tools": ["balance_sheet"], "what_if": [], "proposed_update": [],
                    "ask_which_member": False}
        elif "action" in props:
            data = {"action": "write_answer", "direct_answer": "Here's what I found.",
                    "what_it_means": "Meaning.", "what_you_can_change": "", "warnings": "",
                    "more_tools": [], "reason": ""}
        elif "unsupported_claims" in props:
            data = {"unsupported_claims": [], "answers_the_question": True}
        else:
            data = {"promises": [], "product_picks": [], "risk_mismatch": [],
                    "specific_tax_or_legal": []}
        return SimpleNamespace(stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=10, output_tokens=5),
                               content=[SimpleNamespace(type="text", text=json.dumps(data))])


@pytest.fixture(scope="module")
def langfuse_memory():
    pytest.importorskip("langfuse")
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from langfuse import Langfuse
    from horizon.observability.tracing import LangfuseTracer
    exporter = InMemorySpanExporter()
    client = Langfuse(public_key="pk-test-horizon", secret_key="sk-test",
                      base_url="http://localhost:1", span_exporter=exporter, flush_at=1)
    return LangfuseTracer(client), client, exporter


def test_whole_turn_is_one_langfuse_trace(langfuse_memory):
    tracer, client, exporter = langfuse_memory
    exporter.clear()
    llm = anthropic_json_caller(_FakeAnthropic(), tracer=tracer, name="sonnet")
    judge = anthropic_json_caller(_FakeAnthropic(), model="haiku", tracer=tracer,
                                  name="haiku_check")
    out, rows = _turn(llm, "my account number is 12345678901, what's our net worth?",
                      judge=judge, tracer=tracer)
    client.flush()
    spans = exporter.get_finished_spans()
    trace_ids = {format(s.context.trace_id, "032x") for s in spans}
    assert trace_ids == {out["trace_id"]}                       # everything in ONE trace
    assert rows[0][1]["langfuse_trace_id"] == out["trace_id"]   # audit row links to it
    names = [s.name for s in spans]
    for expected in ("chat_turn", "guardrail", "load_context", "plan", "run_tools",
                     "balance_sheet", "compose", "assemble", "compliance", "finish"):
        assert expected in names
    assert names.count("sonnet") == 2                           # plan + write
    assert names.count("haiku_check") == 2                      # parallel threads, same trace


def test_nothing_unmasked_reaches_langfuse(langfuse_memory):
    tracer, client, exporter = langfuse_memory
    exporter.clear()
    llm = anthropic_json_caller(_FakeAnthropic(), tracer=tracer, name="sonnet")
    judge = anthropic_json_caller(_FakeAnthropic(), model="haiku", tracer=tracer)
    _turn(llm, "my account number is 12345678901, net worth?", judge=judge, tracer=tracer)
    client.flush()
    dumped = json.dumps([dict(s.attributes) for s in exporter.get_finished_spans()], default=str)
    assert "12345678901" not in dumped and "<US_BANK_NUMBER>" in dumped


def test_no_langfuse_keys_means_noop(monkeypatch):
    from horizon.observability.tracing import NoopTracer, make_tracer
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    assert isinstance(make_tracer(), NoopTracer)
