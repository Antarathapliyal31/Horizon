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
from tools.what_if import WhatIfOverrides, apply_overrides

_LABELS = {
    "retirement_spending": "retirement spending",
    "retirement_age": "retirement age",
    "ss_claim_age": "Social Security claim age",
    "surplus_saved_pct": "share of leftover money saved",
    "stocks_pct": "stock percentage",
    "inflation_pct": "inflation rate",
}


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

    if not kept:
        return None, notes
    overrides = WhatIfOverrides.model_validate(kept)
    try:                                   # e.g. retiring at an age you've already passed
        apply_overrides(profile, overrides, settings_from_config())
    except (ValidationError, ValueError):
        notes.append("Those what-if numbers don't fit your profile (for example, a retirement "
                     "age that isn't after your current age), so I didn't run the what-if.")
        return None, notes
    return overrides, notes
