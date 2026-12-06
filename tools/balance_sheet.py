"""
tools/balance_sheet.py — a snapshot of today: what the household owns, grouped
by tax treatment, minus what it owes.

Pure function: takes a validated HouseholdProfile (app code loads it with the
logged-in user's session; the LLM never supplies numbers).
"""
from __future__ import annotations

from models.profile import HouseholdProfile, debt_payoff_year

GROUPS = {
    "cash": "Cash (checking, savings)",
    "non_qualified": "Brokerage (taxable)",
    "qualified": "Pre-tax retirement (e.g. 401(k))",
    "roth": "Roth (tax-free)",
}


def balance_sheet(profile: HouseholdProfile, start_year: int = 2026) -> dict:
    groups = {key: {"label": label, "total": 0.0, "accounts": []} for key, label in GROUPS.items()}
    for a in profile.accounts:
        g = groups[a.type]
        g["total"] += a.balance
        g["accounts"].append({
            "name": a.name, "owner": a.owner, "balance": a.balance,
            "holdings_known": a.type == "cash" or a.holdings is not None,
        })

    total_assets = sum(g["total"] for g in groups.values())
    debts = [{"name": d.name, "type": d.type, "balance": d.balance, "rate": d.rate,
              "monthly_payment": d.monthly_payment,
              "paid_off_year": debt_payoff_year(d, start_year)}
             for d in profile.debts or [] if d.balance > 0]
    liabilities = sum(d["balance"] for d in debts)
    home = profile.home_value or 0.0
    for g in groups.values():
        g["share_of_assets"] = (g["total"] / total_assets) if total_assets else 0.0

    return {
        "tool": "balance_sheet",
        "groups": groups,
        "total_assets": total_assets,
        "debts": debts,
        "home_value": home,
        "total_liabilities": liabilities,
        # total_assets = savings and investments only (what can be spent); the home counts
        # in net worth but never in the retirement math.
        "net_worth": total_assets + home - liabilities,
        "assumptions": [
            {"name": "Account balances", "label": "neutral",
             "value": "As entered by the user; not verified against statements"},
            _debt_assumption(profile),
            ({"name": "Home value", "label": "neutral",
              "value": "As entered; counted in net worth, never spent in the retirement plan"}
             if profile.home_value else
             {"name": "Home value", "label": "conservative",
              "value": "Not entered, so not counted in net worth"}),
            {"name": "Car values", "label": "conservative", "value": "Not counted as assets"},
        ],
    }


def _debt_assumption(profile: HouseholdProfile) -> dict:
    if profile.debts is None:
        return {"name": "Debts", "label": "optimistic",
                "value": "No debt information entered yet, so liabilities show $0"}
    return {"name": "Debts", "label": "neutral",
            "value": "Loan balances, rates and payments as entered; paid off on the current schedule"}
