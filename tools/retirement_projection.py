"""
tools/retirement_projection.py — ONE path with fixed average rates.

Answers "How much will we have when we retire, and does it last?". It is the
same engine Monte Carlo uses, just without the random ups and downs, so it
gives a single straightforward answer (like the "100% covered" page of a
traditional plan). Monte Carlo gives the probability.
"""
from __future__ import annotations

from typing import Optional

from models.profile import HouseholdProfile
from tools.assumptions import assumption_list
from tools.engine import Settings, settings_from_config, simulate


def retirement_projection(profile: HouseholdProfile, start_year: int = 2026,
                          settings: Optional[Settings] = None) -> dict:
    if profile.retirement_spending_goal is None:
        raise ValueError("retirement_spending_goal is required for a retirement projection")
    settings = settings or settings_from_config()
    sim = simulate(profile, settings, start_year)

    # Balance at retirement = end of the last working year
    working = [y for y in sim.years if y["phase"] == "working"]
    retirement = [y for y in sim.years if y["phase"] == "retirement"]
    at_ret = working[-1] if working else None
    if at_ret:
        by_type: dict[str, float] = {}
        for a in profile.accounts:
            by_type[a.type] = by_type.get(a.type, 0.0) + at_ret["balances"][a.name]
        bal_future, bal_today = at_ret["total_balance"], at_ret["total_balance_today"]
    else:   # already retired
        by_type = {}
        for a in profile.accounts:
            by_type[a.type] = by_type.get(a.type, 0.0) + a.balance
        bal_future = bal_today = sum(a.balance for a in profile.accounts)

    first = retirement[0] if retirement else None
    depleted_ages = None
    if sim.depleted_year is not None:
        k = sim.depleted_year - start_year
        depleted_ages = {m.name: m.age + k for m in profile.members}

    return {
        "tool": "retirement_projection",
        "retirement_year": sim.retirement_year,
        "plan_end_year": sim.plan_end_year,
        "balance_at_retirement": bal_future,
        "balance_at_retirement_today_dollars": bal_today,
        "balance_at_retirement_by_type": by_type,
        "first_year_spending": first["spending"] if first else None,
        "first_year_spending_today_dollars": profile.retirement_spending_goal,
        "first_year_social_security": first["ss_income"] if first else None,
        "lasts_through_plan_end": sim.depleted_year is None,
        "money_runs_out_year": sim.depleted_year,
        "money_runs_out_ages": depleted_ages,
        "unfunded_pre_retirement_shortages": sim.unfunded_shortages,
        "yearly_balances": [
            {"year": y["year"], "total": y["total_balance"], "total_today": y["total_balance_today"]}
            for y in sim.years
        ],
        "assumptions": assumption_list(settings, default_holdings_used=sim.default_holdings_used),
        "notes": sim.notes,
    }
