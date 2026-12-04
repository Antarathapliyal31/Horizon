"""
tools/balance_sheet.py — a snapshot of today: what the household owns, grouped
by tax treatment, minus what it owes.

Pure function: takes a validated HouseholdProfile (app code loads it with the
logged-in user's session; the LLM never supplies numbers).
"""
from __future__ import annotations

from models.profile import HouseholdProfile

GROUPS = {
    "cash": "Cash (checking, savings)",
    "non_qualified": "Brokerage (taxable)",
    "qualified": "Pre-tax retirement (e.g. 401(k))",
    "roth": "Roth (tax-free)",
}


def balance_sheet(profile: HouseholdProfile) -> dict:
    groups = {key: {"label": label, "total": 0.0, "accounts": []} for key, label in GROUPS.items()}
    for a in profile.accounts:
        g = groups[a.type]
        g["total"] += a.balance
        g["accounts"].append({
            "name": a.name, "owner": a.owner, "balance": a.balance,
            "holdings_known": a.type == "cash" or a.holdings is not None,
        })

    total_assets = sum(g["total"] for g in groups.values())
    liabilities = 0.0   # the profile does not track loan balances yet
    for g in groups.values():
        g["share_of_assets"] = (g["total"] / total_assets) if total_assets else 0.0

    return {
        "tool": "balance_sheet",
        "groups": groups,
        "total_assets": total_assets,
        "total_liabilities": liabilities,
        "net_worth": total_assets - liabilities,
        "assumptions": [
            {"name": "Account balances", "label": "neutral",
             "value": "As entered by the user; not verified against statements"},
            {"name": "Debts", "label": "optimistic",
             "value": "Loan and mortgage balances are not tracked yet, so liabilities show $0"},
        ],
    }
