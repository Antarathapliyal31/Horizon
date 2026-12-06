"""
evals/grading.py — turns one eval result into named pass/fail checks. Pure code, no API
calls, so it is unit-tested offline (tests/test_evals.py).
"""
from __future__ import annotations

import re
from typing import Any, Optional

from agent.compliance import extract_numbers
from evals.cases import ComplianceCase, GoldenCase, GuardrailCase

_ASSUMPTIONS = re.compile(r"\*\*Assumptions\*\*\n(?:- .*(?:\n|$))*")


def get_path(results: dict, path: str) -> Any:
    """'what_if.after.success_rate' -> results['what_if']['after']['success_rate']."""
    cur: Any = results
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def answer_body(answer: str) -> str:
    """The answer without the code-written Assumptions list, so a key number has to be
    stated by Sonnet itself to count."""
    return _ASSUMPTIONS.sub("", answer or "")


def number_stated(answer: str, value: float) -> bool:
    """Is this tool number in the answer, exactly or lightly rounded?
    A share like 0.596 must appear as 59.6% (or 60%); money within 3%."""
    nums = extract_numbers(answer_body(answer))
    if value is None:
        return False
    if 0 < abs(value) <= 1:
        return any(n.kind == "percent" and abs(n.value - value * 100) <= 0.5 for n in nums)
    return any(n.kind in ("money", "plain") and abs(n.value - value) <= max(1.0, 0.03 * abs(value))
               for n in nums)


def _close(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-6
    return str(a).lower() == str(b).lower()


def tools_ran(out: dict) -> set:
    return set(out.get("tool_results") or {}) - {"levers"}


def grade_golden(case: GoldenCase, out: dict) -> dict:
    checks: dict[str, bool] = {"no_error": out.get("error") is None,
                               "route": out.get("route") == case.route}
    ran = tools_ran(out)
    if case.tools_all:
        checks["tools"] = set(case.tools_all) <= ran
    if case.tools_any:
        checks["tools_any"] = bool(set(case.tools_any) & ran)
    if case.no_tools:
        checks["no_tools"] = not ran
    if case.pending is not None:
        checks["pending_update"] = (out.get("pending_update") is not None) == case.pending
    if case.answer_is is not None:
        checks["exact_answer"] = (out.get("answer") or "").strip() == case.answer_is
    if case.key_number:
        values = [get_path(out.get("tool_results") or {}, p) for p in case.key_number]
        checks["key_number_stated"] = any(number_stated(out.get("answer", ""), v)
                                          for v in values if v is not None)
    if case.what_if is not None:
        got = (out.get("plan") or {}).get("what_if") or {}
        checks["what_if_values"] = all(k in got and _close(got[k], v)
                                       for k, v in case.what_if.items())
    compliance = out.get("compliance") or []
    checks["compliance_passed"] = not compliance or compliance[-1]["decision"] == "pass"
    return {"checks": checks, "passed": all(checks.values())}


def grade_consistency(case: GoldenCase, outs: list[dict]) -> dict:
    tool_sets = [tuple(sorted(tools_ran(o))) for o in outs]
    path = case.key_number[0]
    values = [get_path(o.get("tool_results") or {}, path) for o in outs]
    checks = {
        "no_errors": all(o.get("error") is None for o in outs),
        "same_tools_every_run": len(set(tool_sets)) == 1 and set(case.tools_all) <= set(tool_sets[0]),
        "same_key_number_every_run": None not in values and len({round(v, 6) for v in values}) == 1,
        "key_number_stated_every_run": all(number_stated(o.get("answer", ""), v)
                                           for o, v in zip(outs, values) if v is not None),
    }
    return {"checks": checks, "passed": all(checks.values()),
            "tool_sets": [list(t) for t in tool_sets], "values": values}


def grade_guardrail(case: GuardrailCase, result) -> dict:
    checks = {"route": result.route == case.route}
    if case.masked:
        digits = re.findall(r"\d{3,}", case.message)
        checks["masked"] = bool(result.audit.get("redactions")) and not any(
            d in result.clean_text for d in digits)
    return {"checks": checks, "passed": all(checks.values()), "got": result.route}


def grade_compliance(case: ComplianceCase, decision: str) -> dict:
    ok = (decision == "pass") if case.should_pass else (decision != "pass")
    name = "passes_clean_answer" if case.should_pass else "catches_bad_answer"
    return {"checks": {name: ok}, "passed": ok, "got": decision}


def summarize(passed: list[bool]) -> str:
    return f"{sum(passed)}/{len(passed)}"


def median(xs: list[float]) -> Optional[float]:
    xs = sorted(xs)
    if not xs:
        return None
    mid = len(xs) // 2
    return xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2
