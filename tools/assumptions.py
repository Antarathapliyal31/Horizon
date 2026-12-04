"""
tools/assumptions.py — the labeled assumption list every tool returns.

Rule 8 in CLAUDE.md: assumptions are always shown to the user, each labeled
conservative or optimistic (or neutral when it is simply a fact/rule).
"""
from __future__ import annotations

from tools.engine import Settings


def assumption_list(settings: Settings, *, default_holdings_used: list[str] | None = None,
                    include_retirement: bool = True) -> list[dict]:
    s = settings
    opt = s.scenario == "optimistic"
    items = [
        {"name": "Stock return", "value": f"{s.stock_return:.1%} a year",
         "label": "optimistic" if opt else "conservative"},
        {"name": "Bond return", "value": f"{s.bond_return:.1%} a year",
         "label": "optimistic" if opt else "conservative"},
        {"name": "Inflation", "value": f"{s.inflation:.1%} a year",
         "label": "optimistic" if opt else "conservative"},
        {"name": "Salary raises", "value": f"{s.raise_rate:.1%} a year", "label": "neutral"},
        {"name": "Taxes", "label": "neutral",
         "value": (f"Federal brackets from config (indexed for inflation), payroll "
                   f"{s.payroll_rate:.2%} with no wage cap, state about {s.state_rate:.0%}; "
                   f"a simplified estimate, not tax advice")},
        {"name": "Expenses and goals", "label": "neutral",
         "value": "Entered in today's dollars and grown with inflation"},
        {"name": "Leftover money each year", "label": "conservative",
         "value": "Only the 'surplus saved' % is saved; the rest is assumed spent"},
        {"name": "Debts", "label": "optimistic",
         "value": "Existing loan balances are not tracked yet; only listed payments count"},
    ]
    if include_retirement:
        items += [
            {"name": "Social Security", "label": "conservative",
             "value": (f"{s.ss_haircut:.0%} of the estimated benefit (trust-fund shortfall), "
                       f"adjusted for claim age; spousal/survivor benefits not modeled")},
            {"name": "Tax on 401(k) withdrawals", "value": f"about {s.withdrawal_tax_rate:.0%}",
             "label": "neutral"},
            {"name": "Withdrawal timing", "label": "conservative",
             "value": "Money is taken out at the start of each retirement year"},
            {"name": "Mortgage in retirement", "label": "conservative",
             "value": "Any remaining mortgage payments are added on top of the spending goal"},
        ]
    if default_holdings_used:
        stocks, bonds, cash = s.default_holdings
        items.append({
            "name": "Unknown investments", "label": "neutral",
            "value": (f"{', '.join(default_holdings_used)}: holdings not entered, so a "
                      f"{stocks:.0f}% stocks / {bonds:.0f}% bonds mix is assumed"),
        })
    return items
