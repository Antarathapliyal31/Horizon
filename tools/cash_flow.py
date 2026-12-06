"""
tools/cash_flow.py — money in vs. money out, year by year until retirement.

Answers questions like "Can we afford the house in 2029?". Flags every year
with a shortage, and whether savings can cover it or it is UNFUNDED (the gap
we found in a real advisor's plan: a shortage with no funding source).
"""
from __future__ import annotations

from typing import Optional

from models.profile import HouseholdProfile
from tools.assumptions import assumption_list
from tools.engine import Settings, settings_from_config, simulate


def cash_flow(profile: HouseholdProfile, start_year: int = 2026,
              settings: Optional[Settings] = None) -> dict:
    settings = settings or settings_from_config()
    sim = simulate(profile, settings, start_year)
    rows = [
        {
            "year": y["year"],
            "ages": y["ages"],
            "gross_income": y["gross_income"],
            "taxes": y["taxes"],
            "retirement_contributions": y["employee_contributions"],
            "expenses": y["expenses"],
            "goals": y["goal_outflow"],
            "mortgage": y["mortgage"],
            "loan_payments": y["debt_payments"],
            "debts_remaining": y["debts_remaining"],
            "surplus": y["surplus"],
            "surplus_saved": y["surplus_saved"],
            "shortage_covered_by_savings": y["shortage_covered_by_savings"],
            "unfunded_shortage": y["unfunded_shortage"],
            "total_savings_end_of_year": y["total_balance"],
        }
        for y in sim.years if y["phase"] == "working"
    ]
    shortage_years = [r["year"] for r in rows if r["surplus"] < 0]
    return {
        "tool": "cash_flow",
        "start_year": start_year,
        "retirement_year": sim.retirement_year,
        "years": rows,
        "shortage_years": shortage_years,
        "unfunded_shortages": sim.unfunded_shortages,
        "has_unfunded_shortage": bool(sim.unfunded_shortages),
        "assumptions": assumption_list(settings, default_holdings_used=sim.default_holdings_used,
                                       include_retirement=False),
    }
