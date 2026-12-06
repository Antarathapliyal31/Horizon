"""
agent/overrides.py — check the what-if numbers from the plan form (rule 3).

Each what-if number must appear in the user's own latest message. A number the
LLM worked out itself ("2 years later" -> 62) is dropped, with a note asking
the user for the exact value. Named members must exist. Then the changed
profile copy is validated with the same Pydantic rules as everywhere else.
"""
from __future__ import annotations

from typing import Optional

from pydantic import ValidationError

from horizon.intake.parsing import value_mentioned
from models.profile import HouseholdProfile
from tools.engine import settings_from_config
from tools.what_if import WhatIfOverrides, apply_overrides, current_stocks_pct

_LABELS = {
    "retirement_spending": "retirement spending",
    "retirement_age": "retirement age",
    "ss_claim_age": "Social Security claim age",
    "surplus_saved_pct": "share of leftover money saved",
    "stocks_pct": "stock percentage",
    "inflation_pct": "inflation rate",
}


def _is_current(field: str, value: float, kept: dict, profile: HouseholdProfile) -> bool:
    members = profile.members
    who = kept.get(f"{field}_member")
    if who:
        members = [m for m in members if m.name.lower() == str(who).lower()]
    if field == "retirement_spending":
        return profile.retirement_spending_goal is not None and \
            abs(profile.retirement_spending_goal - value) < 0.5
    if field == "retirement_age":
        return bool(members) and all(m.retirement_age == value for m in members)
    if field == "ss_claim_age":
        return bool(members) and all(m.ss_claim_age == value for m in members)
    if field == "surplus_saved_pct":
        return profile.surplus_saved is not None and abs(profile.surplus_saved.pct - value) < 0.5
    if field == "stocks_pct":
        return abs(current_stocks_pct(profile) - value) < 0.5
    if field == "inflation_pct":
        return abs(settings_from_config().inflation * 100 - value) < 0.01
    return False


def check_overrides(raw: Optional[dict], message: str,
                    profile: HouseholdProfile) -> tuple[Optional[WhatIfOverrides], list[str]]:
    """Returns (checked overrides or None, notes for the user)."""
    if not raw:
        return None, []
    notes: list[str] = []
    kept: dict = {}
    names = {m.name.lower(): m.name for m in profile.members}

    for field, label in _LABELS.items():
        value = raw.get(field)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            notes.append(f"I couldn't read the {label} you gave, so I didn't change it.")
            continue
        if not value_mentioned(message, float(value)):
            notes.append(f"I didn't change the {label} because I couldn't find the exact number "
                         f"in your message. Please tell me the exact value (for example, "
                         f"\"what if we retire at 62?\").")
            continue
        try:
            WhatIfOverrides.model_validate({field: value})
        except ValidationError:
            notes.append(f"A {label} of {value:g} is outside the range I can model, "
                         f"so I didn't change it.")
            continue
        kept[field] = value

    for member_field, value_field in (("retirement_age_member", "retirement_age"),
                                      ("ss_claim_age_member", "ss_claim_age")):
        who = raw.get(member_field)
        if who and value_field in kept:
            if str(who).lower() not in names:
                notes.append(f"I couldn't find {who!s} in your household, so I didn't change "
                             f"the {_LABELS[value_field]}.")
                kept.pop(value_field)
            else:
                kept[member_field] = names[str(who).lower()]

    # A "what-if" with the household's CURRENT values changes nothing ("how long will our
    # money last if we spend 60k?" when 60k is already the goal). Drop those values silently;
    # if nothing is left, the graph runs a normal projection instead.
    for field in list(kept):
        if not field.endswith("_member") and _is_current(field, kept[field], kept, profile):
            kept.pop(field)
            kept.pop(f"{field}_member", None)
    if not kept or all(k.endswith("_member") for k in kept):
        return None, notes
    overrides = WhatIfOverrides.model_validate(kept)
    try:                                   # e.g. retiring at an age you've already passed
        apply_overrides(profile, overrides, settings_from_config())
    except (ValidationError, ValueError):
        notes.append("Those what-if numbers don't fit your profile (for example, a retirement "
                     "age that isn't after your current age), so I didn't run the what-if.")
        return None, notes
    return overrides, notes
