"""
horizon/ui/logic.py — the dashboard's numbers and words, with no Streamlit in it (easy to test).

- baseline():          the saved plan, computed by code on login (no LLM)
- slider_scenario():   the what-if from the sliders: changes a COPY of the profile with the
                       same apply_overrides() the chat's what_if tool uses, then reruns
                       Monte Carlo + the projection. Nothing is saved.
- explain_change():    a plain-English sentence about the change, written by code from the
                       numbers (instant, nothing to check)
- whatif_question():   turns the slider settings into a chat question with the exact numbers,
                       so "Explain this in chat" passes rule 3 (numbers must be in the message)
- fan_chart_frame():   the Monte Carlo fan chart as a table for the chart
- profile_tables():    the saved profile as small read-only tables ("Your profile")
- split_assumptions(): pulls the Assumptions section out of an answer so the chat can fold it
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from models.profile import HouseholdProfile, debt_payoff_year
from tools.balance_sheet import balance_sheet
from tools.engine import settings_from_config
from tools.monte_carlo import monte_carlo
from tools.plan_checker import plan_checker
from tools.retirement_projection import retirement_projection
from tools.what_if import WhatIfOverrides, apply_overrides, current_stocks_pct


def baseline(profile: HouseholdProfile, year: int) -> dict:
    settings = settings_from_config()
    out = {"balance_sheet": balance_sheet(profile, year),
           "plan_checker": plan_checker(profile, year, settings)}
    if profile.retirement_spending_goal is not None:
        out["retirement_projection"] = retirement_projection(profile, year, settings)
        out["monte_carlo"] = monte_carlo(profile, year, settings)
    return out


def slider_scenario(profile: HouseholdProfile, year: int, *, spending: float,
                    retirement_ages: dict[str, int], ss_ages: dict[str, int],
                    stocks_pct: float) -> dict:
    """Apply only the sliders that moved, then rerun the projection and Monte Carlo."""
    settings = settings_from_config()
    p, changes = profile, []

    def apply(o: WhatIfOverrides):
        nonlocal p, settings, changes
        p, settings, c = apply_overrides(p, o, settings)
        changes += c

    if spending != profile.retirement_spending_goal:
        apply(WhatIfOverrides(retirement_spending=spending))
    for m in profile.members:
        if retirement_ages.get(m.name, m.retirement_age) != m.retirement_age:
            apply(WhatIfOverrides(retirement_age=retirement_ages[m.name],
                                  retirement_age_member=m.name))
        if ss_ages.get(m.name, m.ss_claim_age) != m.ss_claim_age:
            apply(WhatIfOverrides(ss_claim_age=ss_ages[m.name], ss_claim_age_member=m.name))
    if round(stocks_pct) != round(current_stocks_pct(profile)):
        apply(WhatIfOverrides(stocks_pct=stocks_pct))
        changes[-1]["from"] = current_stocks_pct(profile)

    return {"changes": changes,
            "retirement_projection": retirement_projection(p, year, settings),
            "monte_carlo": monte_carlo(p, year, settings)}


def _phrase(c: dict) -> str:
    """One change in plain words: 'Sam retiring at 62 instead of 60'."""
    n, old, new = c["name"], c["from"], c["to"]
    who = n.split("'")[0]
    if n.startswith("Retirement spending"):
        return f"spending ${new:,.0f} a year in retirement instead of ${old:,.0f}"
    if n.endswith("'s retirement age"):
        return f"{who} retiring at {new:g} instead of {old:g}"
    if n.endswith("'s Social Security claim age"):
        return f"{who} claiming Social Security at {new:g} instead of {old:g}"
    if n.startswith("Stocks"):
        return f"holding {new:g}% in stocks instead of {old:g}%"
    return f"{n} {new:g} instead of {old:g}"


def _lasting(proj: dict) -> str:
    if proj["lasts_through_plan_end"]:
        return "the money lasts to the end of the plan"
    ages = proj.get("money_runs_out_ages") or {}
    who = " and ".join(f"{n} is {a}" for n, a in ages.items()) if isinstance(ages, dict) else ""
    return f"the money runs out in {proj['money_runs_out_year']}" + (f", when {who}" if who else "")


def explain_change(base: dict, scenario: dict) -> str:
    """One or two plain-English sentences, written by code from the numbers."""
    if not scenario["changes"]:
        return "Move a slider to see how a change would affect your plan."
    parts = [_phrase(c) for c in scenario["changes"]]
    what = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    before = base["monte_carlo"]["success_rate"] * 100
    after = scenario["monte_carlo"]["success_rate"] * 100
    direction = "raises" if after > before else "lowers" if after < before else "keeps"
    text = (f"{what[0].upper() + what[1:]} {direction} the chance your money lasts "
            f"{'at' if direction == 'keeps' else 'from'} {before:.1f}%"
            f"{'' if direction == 'keeps' else f' to {after:.1f}%'}.")
    b, a = _lasting(base["retirement_projection"]), _lasting(scenario["retirement_projection"])
    if a != b:
        text += f" On the average path, {a} (before: {b})."
    return text


def whatif_question(scenario: dict, profile: HouseholdProfile) -> Optional[str]:
    """A chat question with the exact numbers, for the 'Explain this in chat' button."""
    bits = []
    for c in scenario["changes"]:
        n, to = c["name"], c["to"]
        if n.startswith("Retirement spending"):
            bits.append(f"we spend ${to:,.0f} a year in retirement")
        elif n.endswith("'s retirement age"):
            bits.append(f"{n.split(chr(39))[0]} retires at {to:g}")
        elif n.endswith("'s Social Security claim age"):
            bits.append(f"{n.split(chr(39))[0]} claims Social Security at {to:g}")
        elif n.startswith("Stocks"):
            bits.append(f"we hold {to:g}% in stocks")
    if not bits:
        return None
    joined = bits[0] if len(bits) == 1 else ", ".join(bits[:-1]) + " and " + bits[-1]
    return f"What if {joined}? Please explain what changes and what you'd suggest."


def fan_chart_frame(mc: dict, today_dollars: bool = True) -> pd.DataFrame:
    fc = mc["fan_chart"]
    data = fc["today_dollars" if today_dollars else "future_dollars"]
    return pd.DataFrame({"year": fc["years"], **{f"p{k}": v for k, v in data.items()}})


# ---------------------------------------------------------------------------
# "Your profile": what Horizon knows, in plain words (read-only)
# ---------------------------------------------------------------------------

_ACCOUNT_KIND = {"cash": "Cash", "non_qualified": "Taxable investments",
                 "qualified": "Pre-tax retirement", "roth": "Roth"}
_DEBT_KIND = {"mortgage": "Mortgage", "student_loan": "Student loan", "car_loan": "Car loan",
              "credit_card": "Credit card", "other": "Other"}


def _money(x: Optional[float]) -> str:
    return "Not entered" if x is None else f"${x:,.0f}"


def profile_tables(profile: HouseholdProfile, year: int) -> dict[str, list[dict]]:
    """Section title -> rows (column -> text). Empty sections are left out."""
    out: dict[str, list[dict]] = {}
    out["People"] = [{
        "Name": m.name, "Age": m.age, "Salary": _money(m.annual_income),
        "Bonus": _money(m.bonus), "Retires at": m.retirement_age,
        "Social Security (yearly, at 67)": _money(m.ss_estimate),
        "Claims at": m.ss_claim_age} for m in profile.members]
    out["Accounts"] = [{
        "Account": a.name, "Kind": _ACCOUNT_KIND[a.type], "Owner": a.owner,
        "Balance": _money(a.balance),
        "Stocks / bonds": (f"{a.holdings.stocks:g}% / {a.holdings.bonds:g}%" if a.holdings
                           else ("Cash" if a.type == "cash" else "Not entered"))}
        for a in profile.accounts]
    if profile.contributions:
        out["401(k) contributions"] = [{
            "Account": c.account, "You put in": f"{c.employee_pct:g}% of salary",
            "Employer match": (f"{c.employer_match_pct:g}% up to {c.employer_match_cap_pct:g}% "
                               f"of salary" if c.employer_match_cap_pct else "None")}
            for c in profile.contributions]
    if profile.expenses:
        out["Yearly spending"] = [{
            "Item": e.name, "Per year (today's dollars)": _money(e.yearly_amount),
            "From": e.start_year, "Until": e.end_year or "Ongoing"} for e in profile.expenses]
    if profile.debts:
        out["Debts"] = [{
            "Debt": d.name, "Kind": _DEBT_KIND[d.type], "Owed": _money(d.balance),
            "Rate": f"{d.rate * 100:g}%", "Monthly payment": _money(d.monthly_payment),
            "Paid off in": debt_payoff_year(d, year)} for d in profile.debts]
    if profile.goals:
        out["Goals"] = [{"Goal": g.name, "Year": g.target_year,
                         "Amount (today's dollars)": _money(g.amount)} for g in profile.goals]
    out["Retirement plan"] = [{
        "Yearly spending in retirement (today's dollars)": _money(profile.retirement_spending_goal),
        "Risk tolerance": (profile.risk_tolerance or "Not entered").capitalize(),
        "Home value": _money(profile.home_value),
        "Leftover money saved": (f"{profile.surplus_saved.pct:g}% into {profile.surplus_saved.account}"
                                 if profile.surplus_saved else "Not entered"),
        "Debts": ("Not asked yet" if profile.debts is None
                  else f"{len(profile.debts)} listed" if profile.debts else "None")}]
    return out


# ---------------------------------------------------------------------------
# Chat: fold the Assumptions section of an answer
# ---------------------------------------------------------------------------

_ASSUMPTIONS_HEAD = "**Assumptions**\n"


def split_assumptions(answer: str) -> tuple[str, str, str]:
    """(before, assumptions, after). The Assumptions block runs from its heading to the next
    section heading ("**...") or the disclaimer line ("_..."). Works for older answers that
    still have it in the middle. No Assumptions section: (answer, "", "")."""
    start = answer.find("\n\n" + _ASSUMPTIONS_HEAD)
    if start < 0:
        return answer, "", ""
    body_start = start + 2 + len(_ASSUMPTIONS_HEAD)
    ends = [i for i in (answer.find("\n\n**", body_start), answer.find("\n\n_", body_start))
            if i >= 0]
    end = min(ends) if ends else len(answer)
    before = answer[:start]
    after = answer[end:].lstrip("\n")
    return before, answer[body_start:end], after


def net_worth_line(bs: dict) -> str:
    """The small line under the dashboard metrics."""
    parts = []
    if bs.get("home_value"):
        parts.append(f"Home: ${bs['home_value']:,.0f}")
    if bs.get("total_liabilities"):
        parts.append(f"Debts: ${bs['total_liabilities']:,.0f}")
    note = "car values not included" if bs.get("home_value") else \
        "home value not entered; car values not included"
    return " · ".join(parts + [f"Net worth: ${bs['net_worth']:,.0f}"]) + f" ({note})"


# ---------------------------------------------------------------------------
# "Recent changes" on Your profile (from profile_changes)
# ---------------------------------------------------------------------------

def _change_label(field: str) -> str:
    """Wizard box ids and chat paths -> words a person reads."""
    from horizon.intake.fields import FIELD_BY_ID
    from horizon.intake.updates import _label
    if field in FIELD_BY_ID:
        return FIELD_BY_ID[field].label({})
    if field == "profile":
        return "Whole profile"
    return _label(field).capitalize()


def _short(value) -> str:
    text = "" if value is None else str(value)
    return text if len(text) <= 60 else text[:57] + "..."


def change_rows(changes: list[dict]) -> list[dict]:
    rows = []
    for c in changes:
        when = str(c.get("created_at") or "")[:10]
        rows.append({"Date": when, "What changed": _change_label(c.get("field", "")),
                     "From": _short(c.get("old_value")) or "Not set",
                     "To": _short(c.get("new_value")),
                     "How": {"intake": "Form", "chat": "Chat (confirmed)"}.get(
                         c.get("source"), c.get("source") or "")})
    return rows
