"""
agent/graph.py — one chat turn as a LangGraph graph.

  guardrail ──(crisis / hardship / out of scope / invalid / unavailable)──────────────┐
     │ advisor                                                                        │
  load_context ──(profile not complete: finish the form first)───────────────────────┤
     │                                                                                │
  plan  (LLM call 1: write the plan JSON)   ──(update only: Confirm / couple: "who?")─┤
     │                                                                                │
  run_tools  (code) ◄──────────────┐                                                  │
     │                             │ request_more_tools (once)                        │
  compose  (LLM call 2, maybe 3) ──┘   ◄──────────────(retry with feedback, max 2)──┐  │
     │                                                                             │  │
  assemble  (code adds assumptions + disclaimer)                                   │  │
     │                                                                             │  │
  compliance  (checks the WHOLE final answer: code checks + 2 Haiku checks) ───────┘  │
     │  pass                        └──(still failing / code bug / check can't run)──┤
  finish  (save masked question + answer to `messages`, one `audit_log` row) ◄───────┘

The whole turn is one Langfuse trace: a span per node, a span per tool, a generation
per LLM call (see horizon/observability/tracing.py).

Rules this file enforces:
- user_id comes from the caller's auth session (rule 4); nothing here reads it from text.
- The profile is loaded by code with the user's session (RLS) and passed to tools (rule 2).
- Only the masked text from the guardrail is used after the guardrail.
- writer.save_profile is never reachable from the LLM: a proposed update is returned as
  `pending_update`, and the UI calls apply_update() only after the user clicks Confirm (rule 15).
- Any LLM or tool failure ends in a safe fallback message (fail closed).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from agent.compliance import allowed_numbers, check_answer
from agent.compose import assemble, compose
from agent.llm import JsonCaller, LLMError
from agent.overrides import check_overrides
from agent.plan import household_brief, make_plan
from agent.runner import llm_view, merged_assumptions, run_tools
from config.loader import load_assumptions
from horizon.guardrail.guardrail import check_message
from horizon.intake import wizard
from horizon.intake.updates import SETTABLE, UpdateRejected, propose_update
from horizon.observability.audit import build_audit_entry
from horizon.observability.tracing import NoopTracer

HISTORY_LIMIT = 10          # last 5 exchanges
FALLBACK_REPLY = ("Sorry, I couldn't put together a reliable answer just now. Please try again "
                  "in a moment, or I can connect you with a human advisor.")
FINISH_PROFILE_REPLY = ("Let's finish your profile first, so I can give you answers based on "
                        "your real numbers.")
CLARIFY_PREFIX = "Just to check: is that for "


def which_member_question(profile) -> str:
    """Written by code, not the LLM, so it's always the same and easy to spot in history."""
    a, b = (m.name for m in profile.members)
    return f"{CLARIFY_PREFIX}{a} or {b}?"


def statement_text(history: list[dict], text: str) -> str:
    """The user's words that numbers are checked against (rule 3).
    Normally just the latest message. If Horizon's last message was the
    "Just to check: is that for ...?" question, the user's answer and their
    message before it count as one statement."""
    if (len(history) >= 2 and history[-1].get("role") == "assistant"
            and str(history[-1].get("content", "")).startswith(CLARIFY_PREFIX)
            and history[-2].get("role") == "user"):
        return f"{history[-2]['content']}\n{text}"
    return text


@dataclass
class Deps:
    """Everything the graph needs from outside. Tests pass fakes."""
    call_llm: JsonCaller                                   # Sonnet, structured outputs
    load_stored: Callable[[str], dict]                     # households.profile via RLS
    load_history: Callable[[str, str, int], list[dict]]    # messages via RLS
    save_message: Optional[Callable[..., Any]] = None      # writer.write_message
    call_judge: Optional[JsonCaller] = None                # Haiku, compliance checks
    classify: Optional[Callable] = None                    # guardrail classifier (Haiku)
    current_year: Optional[int] = None
    write_audit: Optional[Callable[..., Any]] = None       # writer.write_audit_log
    tracer: Any = None                                     # Langfuse wrapper (NoopTracer if None)
    models: dict = field(default_factory=dict)             # model names, for the audit log


class TurnState(TypedDict, total=False):
    user_id: str
    thread_id: str
    message: str
    clean_text: str
    route: str
    guardrail_audit: dict
    pii_notice: Optional[str]
    profile: Any
    history: list
    plan: dict
    overrides: Any
    notes: list
    requested_tools: list
    tool_results: dict
    more_tools_used: bool
    sections: dict
    answer: str
    pending_update: Any
    compliance_feedback: Optional[str]
    previous_sections: Optional[dict]
    compliance: list                                       # one entry per check, for the audit log
    compliance_decision: str
    retries: int
    llm_calls: int
    error: Optional[str]
    save_error: Optional[str]
    audit_error: Optional[str]


def _span_view(out: dict) -> dict:
    """What a node span shows in Langfuse: small, masked, JSON-friendly."""
    view = {}
    for k, v in out.items():
        if k in ("profile", "history", "tool_results"):      # big; tools have their own spans
            continue
        if k == "pending_update":
            view[k] = getattr(v, "confirmation", None)
        elif k == "overrides":
            view[k] = v.model_dump(exclude_none=True) if v is not None else None
        else:
            view[k] = v
    return view


def build_graph(deps: Deps):
    year = deps.current_year or datetime.now(timezone.utc).year
    tracer = deps.tracer or NoopTracer()

    def traced(name: str, fn, as_type: str = "span"):
        """Run a node inside its own Langfuse span."""
        def wrapper(state: TurnState) -> dict:
            with tracer.span(name, as_type=as_type) as span:
                out = fn(state)
                span.update(output=_span_view(out),
                            level="ERROR" if out.get("route") == "error" else "DEFAULT")
                return out
        return wrapper

    def _tools_ran(state: TurnState) -> list[str]:
        return [k for k in state.get("tool_results", {}) if k != "levers"]

    def fail(state: TurnState, err: Exception) -> dict:
        return {"route": "error", "answer": FALLBACK_REPLY,
                "error": f"{type(err).__name__}: {str(err)[:200]}"}

    # --- nodes ---------------------------------------------------------------

    def guardrail(state: TurnState) -> dict:
        kwargs = {"classify": deps.classify} if deps.classify else {}
        g = check_message(state["message"], **kwargs)
        out = {"route": g.route, "clean_text": g.clean_text, "guardrail_audit": g.audit,
               "pii_notice": g.pii_notice, "llm_calls": 0, "notes": [], "tool_results": {},
               "retries": 0, "compliance": []}
        if g.route != "advisor":
            out["answer"] = g.reply
        return out

    def load_context(state: TurnState) -> dict:
        step = wizard.next_step(deps.load_stored(state["user_id"]), year)
        if step.status != "complete":
            return {"route": "intake", "answer": FINISH_PROFILE_REPLY}
        history = deps.load_history(state["user_id"], state["thread_id"], HISTORY_LIMIT)
        return {"profile": step.profile, "history": history}

    def plan(state: TurnState) -> dict:
        profile, text = state["profile"], state["clean_text"]
        try:
            p = make_plan(deps.call_llm, text, state["history"], profile, list(SETTABLE))
        except (LLMError, ValidationError) as e:
            return fail(state, e)
        # A couple said "I"/"my" and Sonnet can't tell who: code asks, nothing else runs.
        # (For a single person "I" is always the only member, so the flag is ignored.)
        if p.ask_which_member and len(profile.members) == 2:
            return {"plan": p.model_dump(), "answer": which_member_question(profile),
                    "llm_calls": state["llm_calls"] + 1}
        said = statement_text(state["history"], text)
        notes = list(state.get("notes", []))
        overrides, override_notes = check_overrides(p.what_if, said, profile)
        notes += override_notes
        tools = list(p.tools)
        if overrides is not None and "what_if" not in tools:
            tools.append("what_if")
        if overrides is None and p.what_if and not override_notes:
            # every what-if value was the household's current one: answer with the normal
            # projection instead of a what-if that changes nothing
            tools = [t for t in tools if t != "what_if"]
            if "monte_carlo" not in tools:
                tools.append("monte_carlo")

        out = {"plan": p.model_dump(), "overrides": overrides, "requested_tools": tools,
               "llm_calls": state["llm_calls"] + 1}
        if p.proposed_update:
            try:
                proposal = propose_update(profile, p.proposed_update, said, year)
                out["pending_update"] = proposal
                notes.append("This profile change is waiting for the user to click Confirm, "
                             f"and the numbers below don't include it yet: {proposal.confirmation}")
            except UpdateRejected as e:
                notes.append(str(e))
        out["notes"] = notes
        if not tools and out.get("pending_update") is not None:
            out["answer"] = out["pending_update"].confirmation     # no LLM call needed
        return out

    def run(state: TurnState) -> dict:
        try:
            results, notes = run_tools(state["profile"], state.get("requested_tools", []), year,
                                       state.get("overrides"), state.get("tool_results", {}),
                                       tracer=tracer)
        except (ValueError, ValidationError) as e:
            return fail(state, e)
        return {"tool_results": {**state.get("tool_results", {}), **results},
                "notes": state.get("notes", []) + notes}

    def write(state: TurnState) -> dict:
        try:
            r = compose(deps.call_llm, state["clean_text"], state["history"],
                        household_brief(state["profile"]), llm_view(state["tool_results"]),
                        state.get("notes", []),
                        # no extra tools on a compliance retry: fix the answer only
                        allow_more_tools=not state.get("more_tools_used") and not state.get("retries"),
                        compliance_feedback=state.get("compliance_feedback"),
                        previous_sections=state.get("previous_sections"))
        except (LLMError, ValidationError) as e:
            return fail(state, e)
        calls = state["llm_calls"] + 1
        if r.kind == "more_tools":
            return {"more_tools_used": True, "requested_tools": r.tools, "llm_calls": calls}
        return {"sections": r.sections, "llm_calls": calls}

    def comply(state: TurnState) -> dict:
        """Checks the FINAL answer, exactly as the user would see it."""
        if deps.call_judge is None:
            return fail(state, RuntimeError("no compliance checker configured"))
        profile = state["profile"]
        pool = allowed_numbers(state["tool_results"], profile.model_dump(mode="json"),
                               statement_text(state["history"], state["clean_text"]),
                               state.get("notes", []), load_assumptions(), year)
        r = check_answer(state["answer"], judge=deps.call_judge,
                         retries_used=state.get("retries", 0), question=state["clean_text"],
                         tool_view=llm_view(state["tool_results"]), notes=state.get("notes", []),
                         risk_tolerance=profile.risk_tolerance, number_pool=pool,
                         tools_ran=_tools_ran(state), assumptions=merged_assumptions(state["tool_results"]),
                         household=profile.model_dump(mode="json", exclude_none=True))
        log = state.get("compliance", []) + [{
            "attempt": state.get("retries", 0) + 1, "decision": r.decision,
            "issues": r.issues, "swaps": r.swaps, "error": r.error}]
        if r.decision == "pass":
            return {"answer": r.answer, "compliance": log, "compliance_decision": "pass"}
        if r.decision == "retry":
            # keep the rejected draft so the retry EDITS it instead of rewriting from scratch
            return {"sections": {}, "previous_sections": state["sections"],
                    "compliance_feedback": r.feedback,
                    "retries": state.get("retries", 0) + 1, "compliance": log,
                    "compliance_decision": "retry"}
        return {"route": "error", "answer": FALLBACK_REPLY, "compliance": log,
                "compliance_decision": "fallback",
                "error": r.error or "compliance: still failing after retries"}

    def build_answer(state: TurnState) -> dict:
        text = assemble(state["sections"], merged_assumptions(state["tool_results"]),
                        _tools_ran(state))
        if state.get("pii_notice"):
            text += "\n\n" + state["pii_notice"]
        return {"answer": text}

    def finish(state: TurnState) -> dict:
        out: dict = {}
        if not state.get("message", "").strip():          # empty message: nothing to record
            return out
        if deps.save_message is not None and state.get("route") != "invalid":
            try:   # only the masked text is ever stored
                deps.save_message(user_id=state["user_id"], thread_id=state["thread_id"],
                                  role="user", content=state["clean_text"])
                deps.save_message(user_id=state["user_id"], thread_id=state["thread_id"],
                                  role="assistant", content=state["answer"])
            except Exception as e:      # the user still gets the answer
                out["save_error"] = type(e).__name__
        if deps.write_audit is not None:
            # One audit row for every turn. If it fails, the user still gets the answer
            # and the failure is recorded in the turn result and in Langfuse.
            try:
                entry = build_audit_entry(state, models=deps.models,
                                          trace_id=tracer.current_trace_id(), start_year=year)
                deps.write_audit(state["user_id"], entry)
            except Exception as e:
                out["audit_error"] = type(e).__name__
        return out

    # --- edges ---------------------------------------------------------------

    def after_guardrail(state: TurnState) -> str:
        return "load_context" if state["route"] == "advisor" else "finish"

    def after_load(state: TurnState) -> str:
        return "plan" if state.get("route") == "advisor" else "finish"

    def after_plan(state: TurnState) -> str:
        if state.get("answer"):
            return "finish"
        return "run_tools" if state.get("requested_tools") else "compose"

    def after_compose(state: TurnState) -> str:
        if state.get("route") == "error":
            return "finish"
        return "assemble" if state.get("sections") else "run_tools"

    def after_compliance(state: TurnState) -> str:
        return "compose" if state.get("compliance_decision") == "retry" else "finish"

    g = StateGraph(TurnState)
    g.add_node("guardrail", traced("guardrail", guardrail, "guardrail"))
    g.add_node("load_context", traced("load_context", load_context))
    g.add_node("plan", traced("plan", plan, "agent"))
    g.add_node("run_tools", traced("run_tools", run, "chain"))
    g.add_node("compose", traced("compose", write, "agent"))
    g.add_node("compliance", traced("compliance", comply, "evaluator"))
    g.add_node("assemble", traced("assemble", build_answer))
    g.add_node("finish", traced("finish", finish))
    g.add_edge(START, "guardrail")
    g.add_conditional_edges("guardrail", after_guardrail, ["load_context", "finish"])
    g.add_conditional_edges("load_context", after_load, ["plan", "finish"])
    g.add_conditional_edges("plan", after_plan, ["run_tools", "compose", "finish"])
    g.add_conditional_edges("run_tools", lambda s: "finish" if s.get("route") == "error"
                            else "compose", ["compose", "finish"])
    g.add_conditional_edges("compose", after_compose, ["assemble", "run_tools", "finish"])
    g.add_edge("assemble", "compliance")
    g.add_conditional_edges("compliance", after_compliance, ["compose", "finish"])
    g.add_edge("finish", END)
    return g.compile()


def run_turn(deps: Deps, user_id: str, thread_id: str, message: str,
             on_step: Optional[Callable[[str, dict], None]] = None,
             trace_tags: Optional[list] = None) -> dict:
    """One chat turn = one Langfuse trace = one audit_log row.
    user_id MUST come from the authenticated session.
    on_step(node_name, update) is called as each step finishes, so the UI can show
    live progress ("Running the numbers...") instead of a silent spinner."""
    tracer = deps.tracer or NoopTracer()
    with tracer.trace("chat_turn", user_id=user_id, session_id=thread_id, tags=trace_tags) as root:
        state: dict = {}
        for mode, chunk in build_graph(deps).stream(
                {"user_id": user_id, "thread_id": thread_id, "message": message},
                stream_mode=["updates", "values"]):
            if mode == "values":
                state = chunk                       # the full state after each step
            elif on_step is not None:
                for node, update in chunk.items():
                    try:
                        on_step(node, update or {})
                    except Exception:               # progress display must never break a turn
                        pass
        trace_id = tracer.current_trace_id()
        # Only the masked text goes to Langfuse, never the original message.
        root.update(input=state.get("clean_text"), output=state.get("answer"),
                    metadata={"route": state.get("route"), "retries": state.get("retries", 0),
                              "audit_error": state.get("audit_error"),
                              "save_error": state.get("save_error")},
                    level="ERROR" if state.get("route") == "error" else "DEFAULT")
    return {
        "answer": state.get("answer", FALLBACK_REPLY),
        "question": state.get("clean_text"),                # masked, for showing in the chat
        "route": state.get("route"),
        "tool_results": state.get("tool_results", {}),      # full results, for the dashboard
        "pending_update": state.get("pending_update"),      # UI shows Confirm; see apply_update
        "plan": state.get("plan"),
        "notes": state.get("notes", []),
        "llm_calls": state.get("llm_calls", 0),
        "compliance": state.get("compliance", []),
        "guardrail_audit": state.get("guardrail_audit", {}),
        "error": state.get("error"),
        "save_error": state.get("save_error"),
        "audit_error": state.get("audit_error"),
        "trace_id": trace_id,
    }


def real_deps(supabase_client, current_year: Optional[int] = None, tracer=None) -> Deps:
    """Wire the graph to Supabase (reads as the user, RLS), the writer role and Langfuse."""
    from agent.compliance import COMPLIANCE_MODEL
    from agent.llm import ADVISOR_MODEL, anthropic_json_caller
    from horizon.db import writer
    from horizon.db.reader import load_household_json, load_recent_messages
    from horizon.guardrail.classifier import CLASSIFIER_MODEL
    from horizon.observability.tracing import make_tracer
    tracer = tracer or make_tracer()
    return Deps(
        call_llm=anthropic_json_caller(tracer=tracer, name="sonnet"),
        call_judge=anthropic_json_caller(model=COMPLIANCE_MODEL, max_tokens=3000,
                                         tracer=tracer, name="haiku_check"),
        load_stored=lambda uid: load_household_json(supabase_client, uid),
        load_history=lambda uid, tid, n: load_recent_messages(supabase_client, uid, tid, n),
        save_message=writer.write_message,
        write_audit=writer.write_audit_log,
        tracer=tracer,
        models={"advisor": ADVISOR_MODEL, "compliance": COMPLIANCE_MODEL,
                "classifier": CLASSIFIER_MODEL},
        current_year=current_year,
    )
