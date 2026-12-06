"""
tools/what_if.py — rerun the projection and Monte Carlo with changed inputs.

Overrides allowed (CLAUDE.md, tool 7): retirement spending, retirement age,
Social Security claim age, surplus saved %, stocks/bonds mix, inflation.

The overrides here are ALREADY CHECKED by app code (agent/overrides.py): each
number appeared in the user's own message (rule 3). This tool only applies them
to a copy of the profile, validates the copy with Pydantic, and compares
before vs after. The saved profile is never changed.

Also: standard_levers(), the three "What you can change" levers that run with
every projection: spend 10% less, retire 2 years later, claim Social Security at 70.
The 10% and the 2 years are computed here, in code, never by the LLM.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from models.profile import HouseholdProfile
from tools.engine import Settings, settings_from_config, with_overrides
from tools.monte_carlo import monte_carlo
from tools.retirement_projection import retirement_projection

INVESTED_TYPES = ("non_qualified", "qualified", "roth")
MAX_RETIREMENT_AGE = 80


class WhatIfOverrides(BaseModel):
    retirement_spending: Optional[float] = Field(default=None, ge=0)
    retirement_age: Optional[int] = Field(default=None, ge=18, le=MAX_RETIREMENT_AGE)
    retirement_age_member: Optional[str] = None        # None = every member
    ss_claim_age: Optional[int] = Field(default=None, ge=62, le=70)
    ss_claim_age_member: Optional[str] = None          # None = every member
    surplus_saved_pct: Optional[float] = Field(default=None, ge=0, le=100)
    stocks_pct: Optional[float] = Field(default=None, ge=0, le=100)
    inflation_pct: Optional[float] = Field(default=None, ge=0, le=15)

    def is_empty(self) -> bool:
        return all(v is None for k, v in self.model_dump().items() if not k.endswith("_member"))


def _members(profile: HouseholdProfile, name: Optional[str]) -> list[int]:
    if name is None:
        return list(range(len(profile.members)))
    idx = [i for i, m in enumerate(profile.members) if m.name.lower() == name.lower()]
    if not idx:
        raise ValueError(f"No household member named {name!r}")
    return idx


def apply_overrides(profile: HouseholdProfile, o: WhatIfOverrides,
                    settings: Settings) -> tuple[HouseholdProfile, Settings, list[dict]]:
    """Returns (changed profile copy, changed settings, list of changes for display)."""
    data = profile.model_dump(mode="json")
    changes: list[dict] = []

    if o.retirement_spending is not None:
        changes.append({"name": "Retirement spending (today's dollars)",
                        "from": profile.retirement_spending_goal, "to": o.retirement_spending})
        data["retirement_spending_goal"] = o.retirement_spending
    if o.retirement_age is not None:
        for i in _members(profile, o.retirement_age_member):
            m = data["members"][i]
            changes.append({"name": f"{m['name']}'s retirement age",
                            "from": m["retirement_age"], "to": o.retirement_age})
            m["retirement_age"] = o.retirement_age
    if o.ss_claim_age is not None:
        for i in _members(profile, o.ss_claim_age_member):
            m = data["members"][i]
            changes.append({"name": f"{m['name']}'s Social Security claim age",
                            "from": m["ss_claim_age"], "to": o.ss_claim_age})
            m["ss_claim_age"] = o.ss_claim_age
    if o.surplus_saved_pct is not None:
        if data.get("surplus_saved") is None:
            raise ValueError("There's no surplus saving set up to change.")
        changes.append({"name": "Share of leftover money saved (%)",
                        "from": data["surplus_saved"]["pct"], "to": o.surplus_saved_pct})
        data["surplus_saved"]["pct"] = o.surplus_saved_pct
    if o.stocks_pct is not None:
        changes.append({"name": "Stocks in invested accounts (%)", "from": None, "to": o.stocks_pct})
        for a in data["accounts"]:
            if a["type"] in INVESTED_TYPES:
                a["holdings"] = {"stocks": o.stocks_pct, "bonds": 100 - o.stocks_pct, "cash": 0}
    if o.inflation_pct is not None:
        changes.append({"name": "Inflation (%)", "from": round(settings.inflation * 100, 2),
                        "to": o.inflation_pct})
        settings = with_overrides(settings, inflation=o.inflation_pct / 100)

    new_profile = HouseholdProfile.model_validate(data)     # same rules as everywhere else
    return new_profile, settings, changes


def current_stocks_pct(profile: HouseholdProfile) -> float:
    """Balance-weighted stock % of the invested accounts (default mix if unknown)."""
    from config.loader import load_assumptions
    default = float(load_assumptions()["default_holdings"]["stocks"])
    total = weighted = 0.0
    for a in profile.accounts:
        if a.type in INVESTED_TYPES and a.balance > 0:
            pct = a.holdings.stocks if a.holdings is not None else default
            total += a.balance
            weighted += a.balance * pct
    return round(weighted / total) if total else default


def _merge_assumptions(*results: dict) -> list[dict]:
    seen, out = set(), []
    for r in results:
        for a in r.get("assumptions", []):
            if a["name"] not in seen:
                seen.add(a["name"])
                out.append(a)
    return out


def _snapshot(profile: HouseholdProfile, start_year: int, settings: Settings) -> dict:
    proj = retirement_projection(profile, start_year, settings)
    mc = monte_carlo(profile, start_year, settings)
    return {
        "_assumptions": _merge_assumptions(proj, mc),
        "success_rate": mc["success_rate"],
        "lasts_through_plan_end": proj["lasts_through_plan_end"],
        "money_runs_out_ages": proj["money_runs_out_ages"],
        "balance_at_retirement_today_dollars": proj["balance_at_retirement_today_dollars"],
        "first_year_spending_today_dollars": proj["first_year_spending_today_dollars"],
    }


def what_if(profile: HouseholdProfile, overrides: WhatIfOverrides, start_year: int = 2026,
            settings: Optional[Settings] = None) -> dict:
    if profile.retirement_spending_goal is None and overrides.retirement_spending is None:
        raise ValueError("A retirement spending goal is needed for a what-if.")
    settings = settings or settings_from_config()
    new_profile, new_settings, changes = apply_overrides(profile, overrides, settings)
    before = _snapshot(profile, start_year, settings) if profile.retirement_spending_goal else None
    after = _snapshot(new_profile, start_year, new_settings)
    # The what-if reruns the projection and Monte Carlo, so it carries their assumptions
    # (with the changed values, e.g. inflation 4%) for the answer's Assumptions section.
    assumptions = after.pop("_assumptions")
    if before is not None:
        before.pop("_assumptions", None)
    return {"tool": "what_if", "changes": changes, "before": before, "after": after,
            "assumptions": assumptions}


def standard_levers(profile: HouseholdProfile, start_year: int = 2026,
                    settings: Optional[Settings] = None,
                    base_success_rate: Optional[float] = None) -> list[dict]:
    """The three fixed levers. Each reruns Monte Carlo once (~0.4 s)."""
    if profile.retirement_spending_goal is None:
        return []
    settings = settings or settings_from_config()
    if base_success_rate is None:
        base_success_rate = monte_carlo(profile, start_year, settings)["success_rate"]

    candidates: list[tuple[str, str, WhatIfOverrides]] = []
    spend = round(profile.retirement_spending_goal * 0.9, -2)          # 10% less, nearest $100
    candidates.append(("spend_less", f"Spend 10% less in retirement (${spend:,.0f} a year)",
                       WhatIfOverrides(retirement_spending=spend)))

    later = [(m.name, m.retirement_age + 2) for m in profile.members]
    if all(age <= MAX_RETIREMENT_AGE for _, age in later):
        data = profile.model_dump(mode="json")
        for m in data["members"]:
            m["retirement_age"] += 2
        names = " and ".join(f"{n} at {a}" for n, a in later)
        candidates.append(("retire_later", f"Retire 2 years later ({names})", data))

    if any(m.ss_claim_age < 70 for m in profile.members):
        candidates.append(("claim_ss_at_70", "Claim Social Security at 70",
                           WhatIfOverrides(ss_claim_age=70)))

    levers = []
    for lever_id, label, change in candidates:
        if isinstance(change, WhatIfOverrides):
            p, s, _ = apply_overrides(profile, change, settings)
        else:                                           # retire_later: per-member ages
            p, s = HouseholdProfile.model_validate(change), settings
        after = monte_carlo(p, start_year, s)["success_rate"]
        levers.append({"id": lever_id, "label": label,
                       "success_rate_before": base_success_rate,
                       "success_rate_after": after,
                       "change_points": round((after - base_success_rate) * 100, 1)})
    return levers
