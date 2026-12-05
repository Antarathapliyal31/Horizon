"""
horizon/ui/progress.py — plain-English progress lines while a chat turn runs.

agent/graph.run_turn calls on_step(node, update) as each step FINISHES. Each line here
says what just happened or what is happening next, so the user sees the work instead
of a silent "Thinking..." for 10-20 seconds.
"""
from __future__ import annotations

from typing import Optional

TOOL_LABELS = {
    "balance_sheet": "your net worth",
    "cash_flow": "year-by-year cash flow",
    "retirement_projection": "your retirement projection",
    "monte_carlo": "1,000 market simulations",
    "plan_checker": "a check for gaps in your plan",
    "tax_strategies": "tax strategies",
    "what_if": "your what-if",
}


def _tools(names: list[str]) -> str:
    labels = [TOOL_LABELS.get(n, n) for n in names]
    if "monte_carlo" in names and "retirement_projection" not in names:
        labels.insert(names.index("monte_carlo"), TOOL_LABELS["retirement_projection"])
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]


def step_message(node: str, update: dict) -> Optional[str]:
    """One line for the progress box, or None to stay quiet for this step."""
    if node == "guardrail":
        if update.get("pii_notice"):
            return "Removed a sensitive number from your message and checked it for safety"
        return "Checked your message for safety and privacy"
    if node == "load_context":
        return None if update.get("answer") else "Loaded your saved plan"
    if node == "plan":
        if update.get("route") == "error" or update.get("answer"):
            return None
        tools = update.get("requested_tools") or []
        return f"Running the numbers: {_tools(tools)}..." if tools else "Writing your answer..."
    if node == "run_tools":
        return None if update.get("route") == "error" else "Writing your answer..."
    if node == "compose":
        if update.get("more_tools_used") and not update.get("sections"):
            more = update.get("requested_tools") or []
            return f"Running a few more numbers: {_tools(more)}..." if more else None
        return None
    if node == "assemble":
        return "Double-checking every number and claim in the answer..."
    if node == "compliance":
        if update.get("compliance_decision") == "retry":
            return "Found something to fix, rewriting that part..."
        if update.get("compliance_decision") == "pass":
            return "Answer checked"
    return None
