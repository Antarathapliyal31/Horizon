"""
tools/tax_strategies.py — "How can we lower our taxes?" (general, educational)

  1. Employer match: are you getting the full match, or leaving free money behind?
  2. Contribution room: how much more fits in the 401(k) and an IRA this year.
  3. Roth IRA: can you contribute directly, partly, or do you need a backdoor Roth?
  4. Roth conversions: in the low-income years between retirement and Social
     Security, how much 401(k) money could move to a Roth while staying in the
     12% bracket, or in the 22% bracket. Both are shown; the user decides.

Every limit, bracket and income threshold comes from config/assumptions.yaml.
Every output ends with the same disclaimer.
"""
from __future__ import annotations

from typing import Optional

from config.loader import k401_limits, load_assumptions
from models.profile import HouseholdProfile, _effective_k401_limit
from tools.engine import Settings, federal_tax, settings_from_config, simulate

DISCLAIMER = "Consult a tax professional for your situation."


def _filing(profile: HouseholdProfile) -> str:
    return "married_filing_jointly" if profile.marital_status == "married" else "single"


def _bracket_top(brackets: list[list], rate: float) -> float:
    for upper, r in brackets:
        if abs(float(r) - rate) < 1e-9:
            return float(upper)
    raise ValueError(f"No {rate:.0%} bracket in config")


def _ira_limit(age: int, cfg: dict) -> float:
    ira = cfg["retirement_limits"]["ira"]
    return float(ira["contribution"]) + (float(ira["catchup_50plus"]) if age >= 50 else 0.0)


# ---------------------------------------------------------------------------
# 1 + 2. Employer match and contribution room (this year)
# ---------------------------------------------------------------------------

def _match_and_room(profile: HouseholdProfile, cfg: dict) -> tuple[list, list]:
    limits = k401_limits()
    members = {m.name: m for m in profile.members}
    accounts = {a.name: a for a in profile.accounts}
    match_items, room_items = [], []

    for c in profile.contributions:
        acct = accounts[c.account]
        if acct.type not in ("qualified", "roth"):
            continue
        m = members[acct.owner]
        salary = m.annual_income
        if salary <= 0:
            continue
        # Employer match
        if c.employer_match_pct > 0 and c.employer_match_cap_pct > 0:
            short_pct = max(c.employer_match_cap_pct - c.employee_pct, 0.0)
            missed = salary * short_pct / 100 * c.employer_match_pct / 100
            match_items.append({
                "member": m.name, "account": c.account,
                "contributing_pct": c.employee_pct,
                "needed_for_full_match_pct": c.employer_match_cap_pct,
                "getting_full_match": short_pct == 0,
                "missed_match_per_year": missed,
            })
        # 401(k) room this year (age-based limit)
        limit = _effective_k401_limit(m.age, limits)
        contributing = min(salary * c.employee_pct / 100, limit)
        room_items.append({
            "member": m.name, "account": c.account, "limit": limit,
            "contributing": contributing, "room_left": max(limit - contributing, 0.0),
        })

    # IRA room: the profile doesn't track IRA contributions, so assume none yet.
    household_income = sum(m.annual_income + m.bonus for m in profile.members)
    for m in profile.members:
        own_income = m.annual_income + m.bonus
        spousal = profile.marital_status == "married" and own_income == 0 and household_income > 0
        if own_income > 0 or spousal:
            room_items.append({
                "member": m.name, "account": "IRA (traditional or Roth)",
                "limit": _ira_limit(m.age, cfg), "contributing": 0.0,
                "room_left": _ira_limit(m.age, cfg),
                "note": ("Spousal IRA: allowed on a working spouse's income when filing jointly"
                         if spousal else "Assumes no IRA contributions yet this year"),
            })
    return match_items, room_items


# ---------------------------------------------------------------------------
# 3. Direct Roth IRA vs backdoor Roth
# ---------------------------------------------------------------------------

def _roth_ira_eligibility(profile: HouseholdProfile, cfg: dict) -> dict:
    filing = _filing(profile)
    lim = cfg["roth_ira_income_limits"][filing]
    start, end = float(lim["phase_out_start"]), float(lim["phase_out_end"])
    accounts = {a.name: a for a in profile.accounts}
    members = {m.name: m for m in profile.members}
    pretax = 0.0
    for c in profile.contributions:
        acct = accounts[c.account]
        if acct.type == "qualified":
            pretax += members[acct.owner].annual_income * c.employee_pct / 100
    gross = sum(m.annual_income + m.bonus for m in profile.members)
    magi = max(gross - pretax, 0.0)   # rough MAGI estimate

    if magi < start:
        status, fraction = "direct", 1.0
        explanation = "Income is under the limit, so you can contribute to a Roth IRA directly."
    elif magi < end:
        status, fraction = "partial", (end - magi) / (end - start)
        explanation = ("Income is in the phase-out range, so only part of the yearly amount "
                       "can go into a Roth IRA directly.")
    else:
        status, fraction = "backdoor", 0.0
        explanation = ("Income is over the limit for direct Roth IRA contributions. A 'backdoor "
                       "Roth' (non-deductible traditional IRA contribution, then convert) is a "
                       "common route. The benefit is tax-free growth. Caution: the pro-rata rule "
                       "means existing pre-tax IRA balances can make part of the conversion taxable.")
    return {
        "filing_status": filing, "estimated_magi": magi,
        "phase_out_start": start, "phase_out_end": end,
        "status": status, "allowed_fraction_of_limit": fraction,
        "explanation": explanation,
    }


# ---------------------------------------------------------------------------
# 4. Roth conversions in the gap years (12% and 22% scenarios)
# ---------------------------------------------------------------------------

def _roth_conversions(profile: HouseholdProfile, start_year: int, settings: Settings,
                      cfg: dict) -> dict:
    filing = _filing(profile)
    brackets = cfg["tax_brackets"][filing]
    std = float(cfg["tax_brackets"]["standard_deduction"][filing])
    sim = simulate(profile, settings, start_year)
    qualified = [a.name for a in profile.accounts if a.type == "qualified"]

    base = {"available": False, "scenarios": {}}
    if not qualified:
        base["reason"] = "No pre-tax retirement accounts to convert."
        return base

    ss_starts = [start_year + (m.ss_claim_age - m.age) for m in profile.members if m.ss_estimate]
    if not ss_starts:
        base["reason"] = ("No Social Security estimate entered, so the low-income window "
                          "can't be found yet.")
        return base
    window_start, window_end = sim.retirement_year, min(ss_starts) - 1
    if window_end < window_start:
        base["reason"] = "Social Security starts by retirement, so there are no gap years."
        return base

    by_year = {y["year"]: y for y in sim.years}
    ret_row = by_year.get(window_start - 1)
    balance_left = (sum(ret_row["balances"][n] for n in qualified) if ret_row
                    else sum(a.balance for a in profile.accounts if a.type == "qualified"))

    scenarios = {}
    for rate in (0.12, 0.22):
        top = _bracket_top(brackets, rate)
        remaining = balance_left
        years, total_conv, total_tax = [], 0.0, 0.0
        conv_today = tax_today = 0.0            # same amounts in today's buying power
        for year in range(window_start, window_end + 1):
            row = by_year.get(year)
            if row is None:
                break
            index = by_year[year - 1]["inflation_index"] if (year - 1) in by_year else 1.0
            # Ordinary income already this year: 401(k) withdrawals for spending
            existing = sum(row.get("withdrawals", {}).get(n, 0.0) for n in qualified)
            ceiling = (top + std) * index          # taxable-income ceiling, as gross income
            room = max(ceiling - existing, 0.0)
            conv = min(room, remaining)
            if conv <= 0:
                continue
            tax = (federal_tax(max(existing + conv - std * index, 0), brackets, index)
                   - federal_tax(max(existing - std * index, 0), brackets, index))
            remaining -= conv
            total_conv += conv
            total_tax += tax
            conv_today += conv / index
            tax_today += tax / index
            years.append({"year": year, "convert": conv, "federal_tax_on_conversion": tax,
                          "convert_today_dollars": conv / index,
                          "federal_tax_today_dollars": tax / index})
        scenarios[f"fill_{int(rate * 100)}pct"] = {
            "bracket": rate,
            "years": years,
            "total_converted": total_conv,
            "total_federal_tax": total_tax,
            "total_converted_today_dollars": conv_today,
            "total_federal_tax_today_dollars": tax_today,
            "average_tax_rate_on_conversions": (total_tax / total_conv) if total_conv else 0.0,
            "pre_tax_balance_left_after_window": max(remaining, 0.0),
        }

    s12, s22 = scenarios["fill_12pct"], scenarios["fill_22pct"]
    if s12["pre_tax_balance_left_after_window"] < 1:
        comparison = ("Filling only the 12% bracket already converts the whole pre-tax balance "
                      "in this window, so filling to 22% would convert the same amount but pay "
                      f"about ${s22['total_federal_tax'] - s12['total_federal_tax']:,.0f} more "
                      "federal tax.")
    else:
        comparison = (f"Filling to 22% converts about "
                      f"${s22['total_converted'] - s12['total_converted']:,.0f} more, for about "
                      f"${s22['total_federal_tax'] - s12['total_federal_tax']:,.0f} more federal "
                      "tax now, and leaves less in the 401(k) to be taxed later.")

    return {
        "available": True,
        "comparison": comparison,
        "window": {"start_year": window_start, "end_year": window_end,
                   "years": window_end - window_start + 1},
        "pre_tax_balance_at_retirement": balance_left,
        "scenarios": scenarios,
        "how_to_choose": ("Filling the 12% bracket converts less but at a low rate. Filling the "
                          "22% bracket moves more out of the 401(k) now, which can lower taxes "
                          "later when Social Security and required withdrawals stack up. With a "
                          "large 401(k), the 12% option may leave much of it unconverted."),
        "pay_tax_from": ("Pay the conversion tax from other savings, not from the money being "
                         "converted, so the full amount keeps growing tax-free."),
    }


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------

def tax_strategies(profile: HouseholdProfile, start_year: int = 2026,
                   settings: Optional[Settings] = None) -> dict:
    settings = settings or settings_from_config()
    cfg = load_assumptions()
    match_items, room_items = _match_and_room(profile, cfg)
    return {
        "tool": "tax_strategies",
        "employer_match": match_items,
        "missed_match_total_per_year": sum(i["missed_match_per_year"] for i in match_items),
        "contribution_room": room_items,
        "roth_ira": _roth_ira_eligibility(profile, cfg),
        "roth_conversions": _roth_conversions(profile, start_year, settings, cfg),
        "assumptions": [
            {"name": "Tax figures", "label": "neutral",
             "value": "IRS limits, brackets and Roth income limits from config for the current year"},
            {"name": "Income for Roth limits", "label": "neutral",
             "value": "Estimated as wages plus bonus minus pre-tax 401(k) contributions"},
            {"name": "Conversion estimates", "label": "neutral",
             "value": ("Federal tax only, using the fixed-rate projection; brackets grow with "
                       "inflation; state tax not included")},
        ],
        "disclaimer": DISCLAIMER,
    }
