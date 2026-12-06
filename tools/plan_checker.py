"""
tools/plan_checker.py — "Is our plan missing anything?"

Finds gaps and mistakes, the kind a human-made plan can miss (a shortage year
with no funding source, an emergency fund drained by a down payment, holdings
nobody entered, 0% of leftover money saved).

Two sources of findings:
  1. Engine-based checks: run the fixed-rate simulation and look at the years.
  2. Profile warnings: HouseholdProfile.cross_field_warnings() (step 2),
     passed through so the rules live in one place.

Each finding: {id, severity: high | medium | low, message, details}.
"""
from __future__ import annotations

from typing import Optional

from models.profile import HouseholdProfile
from tools.engine import Settings, settings_from_config, simulate

from config.loader import load_assumptions

_SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}
HIGH_INTEREST_RATE = float(load_assumptions()["debts"]["high_interest_rate"])


def plan_checker(profile: HouseholdProfile, start_year: int = 2026,
                 settings: Optional[Settings] = None) -> dict:
    settings = settings or settings_from_config()
    sim = simulate(profile, settings, start_year)
    findings: list[dict] = []

    def add(fid: str, severity: str, message: str, **details):
        findings.append({"id": fid, "severity": severity, "message": message,
                         "details": details})

    # 1. Shortage years that savings can't cover (no funding source)
    for s in sim.unfunded_shortages:
        add("unfunded_shortage", "high",
            f"{s['year']}: a shortage of ${s['shortage']:,.0f}, of which "
            f"${s['unfunded']:,.0f} has no funding source.",
            year=s["year"], shortage=s["shortage"], unfunded=s["unfunded"])

    # 2. Money runs out in retirement (fixed-rate path)
    if profile.retirement_spending_goal is None:
        add("no_spending_goal", "medium",
            "No retirement spending goal is set, so the plan can't check whether savings last.")
    elif sim.depleted_year is not None:
        k = sim.depleted_year - start_year
        ages = {m.name: m.age + k for m in profile.members}
        add("money_runs_out", "high",
            f"With average returns, savings run out in {sim.depleted_year}.",
            year=sim.depleted_year, ages=ages)

    # 3. Emergency fund after each planned purchase (e.g. house down payment)
    cash_names = [a.name for a in profile.accounts if a.type == "cash"]
    by_year = {y["year"]: y for y in sim.years}
    for g in profile.goals:
        row = by_year.get(g.target_year)
        if row is None or row["phase"] != "working":
            continue
        cash_after = sum(row["balances"][n] for n in cash_names)
        monthly = (row["expenses"] + row["mortgage"] + row["debt_payments"]) / 12
        if monthly > 0 and cash_after < 3 * monthly:
            add("emergency_fund_after_goal", "medium",
                f"After the '{g.name}' purchase in {g.target_year}, cash savings "
                f"(${cash_after:,.0f}) fall below 3 months of expenses "
                f"(${3 * monthly:,.0f}).",
                goal=g.name, year=g.target_year, cash_after=cash_after,
                three_months=3 * monthly)

    # 3b. High-interest debt (credit cards etc.): paying it down usually beats investing
    for d in profile.debts or []:
        if d.balance > 0 and d.rate >= HIGH_INTEREST_RATE:
            add("high_interest_debt", "medium",
                f"'{d.name}' has a high interest rate. Paying it down early usually "
                f"saves more than investing that money would earn.", debt=d.name)

    # 4. Leftover money: no rule set (0% is caught by the profile warnings)
    if profile.surplus_saved is None:
        add("surplus_not_saved", "medium",
            "No 'surplus saved' rule is set, so all money left over each year is "
            "assumed spent. Saving part of it can change the outlook a lot.")

    # 5. Social Security estimates missing
    for m in profile.members:
        if m.ss_estimate is None:
            add("missing_social_security", "low",
                f"No Social Security estimate for {m.name}; the plan assumes $0. "
                f"An estimate is available at ssa.gov/myaccount.", member=m.name)

    # 6. Profile-level warnings from step 2 (expenses > income, emergency fund now,
    #    one income, 401(k) limit, unclassified holdings, stale balances,
    #    risk mismatch, 0% surplus saved)
    for w in profile.cross_field_warnings(current_year=start_year):
        severity = "high" if w.startswith("Annual expenses") else "medium"
        add("profile_warning", severity, w)

    findings.sort(key=lambda f: _SEVERITY_ORDER[f["severity"]])
    counts = {s: sum(1 for f in findings if f["severity"] == s) for s in _SEVERITY_ORDER}
    return {
        "tool": "plan_checker",
        "findings": findings,
        "counts": counts,
        "ok": counts["high"] == 0,
        "assumptions": [
            {"name": "How gaps are found", "label": "neutral",
             "value": "Uses the fixed-rate projection; Monte Carlo shows how market swings change this"},
        ],
    }
