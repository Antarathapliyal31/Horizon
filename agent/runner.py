"""
agent/runner.py — the "run" step: code runs the tools the plan chose. No LLM here.

- Tools always run in a fixed order, each at most once.
- monte_carlo always comes with retirement_projection (average path + chance).
- Whenever a projection runs, the three standard levers run too
  (spend 10% less, retire 2 years later, claim Social Security at 70).
- Every tool gets the validated HouseholdProfile loaded by app code (rule 2).

Full results go to the UI dashboard and to compliance (step 10). The LLM gets a
compact copy: big year-by-year arrays removed, numbers rounded, strings escaped.
"""
from __future__ import annotations

from typing import Optional

from agent.plan import TOOL_NAMES
from horizon.guardrail.escape import escape_strings
from models.profile import HouseholdProfile
from tools.balance_sheet import balance_sheet
from tools.cash_flow import cash_flow
from tools.engine import settings_from_config
from tools.monte_carlo import monte_carlo
from tools.plan_checker import plan_checker
from tools.retirement_projection import retirement_projection
from tools.tax_strategies import tax_strategies
from tools.what_if import WhatIfOverrides, standard_levers, what_if

NEEDS_SPENDING_GOAL = {"retirement_projection", "monte_carlo", "what_if"}
PROJECTION_TOOLS = {"retirement_projection", "monte_carlo", "what_if"}
_DROP_FOR_LLM = {"yearly_balances", "fan_chart", "assumptions"}
# Shares stored as 0.596 are shown to the LLM as "59.6%", so it never converts them itself.
_PERCENT_KEYS = {"success_rate", "success_rate_before", "success_rate_after", "share",
                 "share_with_unfunded_pre_retirement_shortage"}


def expand(names: list[str]) -> list[str]:
    wanted = set(names)
    if "monte_carlo" in wanted:
        wanted.add("retirement_projection")
    return [t for t in TOOL_NAMES if t in wanted]


def run_tools(profile: HouseholdProfile, names: list[str], start_year: int,
              overrides: Optional[WhatIfOverrides] = None,
              already: Optional[dict] = None, tracer=None) -> tuple[dict, list[str]]:
    """Runs the tools not already in `already`. Returns (new results, notes).
    tracer: each tool becomes a Langfuse "tool" span with its inputs and summary outputs."""
    from horizon.observability.audit import tools_called
    from horizon.observability.tracing import NoopTracer
    tracer = tracer or NoopTracer()
    already = already or {}
    settings = settings_from_config()
    results, notes = {}, []
    for name in expand(names):
        if name in already:
            continue
        if name in NEEDS_SPENDING_GOAL and profile.retirement_spending_goal is None:
            notes.append("I need your retirement spending goal before I can run a projection.")
            continue
        if name == "what_if" and overrides is None:
            continue
        with tracer.span(name, as_type="tool", input={"start_year": start_year}) as span:
            if name == "balance_sheet":
                results[name] = balance_sheet(profile, start_year)
            elif name == "cash_flow":
                results[name] = cash_flow(profile, start_year, settings)
            elif name == "retirement_projection":
                results[name] = retirement_projection(profile, start_year, settings)
            elif name == "monte_carlo":
                results[name] = monte_carlo(profile, start_year, settings)
            elif name == "plan_checker":
                results[name] = plan_checker(profile, start_year, settings)
            elif name == "tax_strategies":
                results[name] = tax_strategies(profile, start_year, settings)
            elif name == "what_if":
                results[name] = what_if(profile, overrides, start_year, settings)
            span.update(output=tools_called({name: results[name]}, start_year, overrides)[0])

    have = {**already, **results}
    if (PROJECTION_TOOLS & set(results)) and "levers" not in have \
            and profile.retirement_spending_goal is not None:
        base = have.get("monte_carlo", {}).get("success_rate")
        with tracer.span("levers", as_type="tool") as span:
            results["levers"] = standard_levers(profile, start_year, settings,
                                                base_success_rate=base)
            span.update(output=results["levers"])
    return results, notes


def merged_assumptions(results: dict) -> list[dict]:
    """Every assumption from every tool that ran, once each, in order."""
    seen, out = set(), []
    for r in results.values():
        if isinstance(r, dict):
            for a in r.get("assumptions", []):
                if a["name"] not in seen:
                    seen.add(a["name"])
                    out.append(a)
    return out


def _round(x):
    if isinstance(x, bool) or not isinstance(x, float):
        return x
    return round(x) if abs(x) >= 100 else round(x, 3)


def _compact(obj):
    if isinstance(obj, dict):
        return {k: (f"{v * 100:.1f}%" if k in _PERCENT_KEYS and isinstance(v, float)
                    else _compact(v))
                for k, v in obj.items() if k not in _DROP_FOR_LLM}
    if isinstance(obj, list):
        return [_compact(v) for v in obj]
    return _round(obj)


def llm_view(results: dict) -> dict:
    """What Sonnet sees: no big arrays, rounded numbers, escaped strings."""
    return escape_strings(_compact(results))
