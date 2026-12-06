"""
horizon/intake/updates.py — profile updates from chat ("I got a raise, I make $200K now").

The LLM may only PROPOSE a change, as a small structured operation:
  {"op": "set", "path": "members.Sam.annual_income", "value": 200000}
  {"op": "add_goal", "goal": {"name": "House", "type": "house", "target_year": 2029, ...}}
  {"op": "add_expense", "expense": {"name": "Daycare", "yearly_amount": 18000, "start_year": 2027}}
  {"op": "add_debt", "debt": {"name": "Car loan", "type": "car_loan", "balance": 20000,
                               "rate": 0.07, "monthly_payment": 450}}
  {"op": "remove_debt", "name": "Car loan"}          ("I paid off my car loan")

Code then (CLAUDE.md "Profile updates from chat"):
  1. checks the path is on the allowlist
  2. checks every number was actually said in the user's message (rule 3)
  3. validates the whole updated profile with Pydantic (same rules as intake)
  4. builds a confirmation: "Update Sam's annual income from $185,000 to $200,000?"
  5. ONLY after the user confirms, apply_update() saves through the writer and
     records old -> new values (profile_changes, source="chat").
"""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from pydantic import ValidationError

from horizon.intake.parsing import RISK_KEYWORDS, parse_choice, value_mentioned
from models.profile import HouseholdProfile

# path pattern -> kind of value
SETTABLE: dict[str, str] = {
    "members.*.annual_income": "money",
    "members.*.bonus": "money",
    "members.*.age": "number",
    "members.*.retirement_age": "number",
    "members.*.ss_estimate": "money",
    "members.*.ss_claim_age": "number",
    "accounts.*.balance": "money",
    "contributions.*.employee_pct": "percent",
    "expenses.*.yearly_amount": "money",
    "retirement_spending_goal": "money",
    "surplus_saved.pct": "percent",
    "risk_tolerance": "choice",
    "home_value": "money",
    "debts.*.balance": "money",
    "debts.*.monthly_payment": "money",
    "debts.*.rate": "rate",                 # stored as a decimal, said as a percent
}
MONEY_FIELDS = {"annual_income", "bonus", "ss_estimate", "balance", "yearly_amount",
                "retirement_spending_goal", "amount", "monthly_payment", "home_value"}
RATE_FIELDS = {"mortgage_rate", "rate"}     # decimals (0.065) said as percents ("6.5%")
_LIST_KEYS = {"members": "name", "accounts": "name", "expenses": "name", "goals": "name",
              "contributions": "account", "debts": "name"}


class UpdateRejected(ValueError):
    """User-facing reason the proposed change can't be made."""


@dataclass
class Proposal:
    new_profile: HouseholdProfile
    changes: list[dict]
    confirmation: str
    warnings: list[str] = field(default_factory=list)
    user_message: str = ""


# ---------------------------------------------------------------------------
# Flatten a profile into {"members.Sam.annual_income": 185000, ...} for diffs
# ---------------------------------------------------------------------------

def flatten(profile_dict: dict) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in profile_dict.items():
        if key in _LIST_KEYS and isinstance(value, list):
            id_key = _LIST_KEYS[key]
            for item in value:
                for f, v in item.items():
                    if isinstance(v, dict) or f == id_key:
                        continue
                    flat[f"{key}.{item[id_key]}.{f}"] = v
        elif isinstance(value, dict):
            for f, v in value.items():
                flat[f"{key}.{f}"] = v
        else:
            flat[key] = value
    return flat


def _label(path: str) -> str:
    parts = path.split(".")
    nice = parts[-1].replace("_", " ")
    if len(parts) == 3:
        return f"{parts[1]}'s {nice}" if parts[0] == "members" else f"{parts[1]} {nice}"
    if len(parts) == 2:
        return f"{parts[0].replace('_', ' ')} {nice}"
    return nice


def _fmt(path: str, value: Any) -> str:
    if value is None:
        return "not set"
    if path.split(".")[-1] in MONEY_FIELDS and isinstance(value, (int, float)):
        return f"${value:,.0f}"
    if path.split(".")[-1] in RATE_FIELDS and isinstance(value, (int, float)):
        return f"{value * 100:g}%"
    return str(value)


def _require_mentioned(message: str, value: Any, what: str) -> None:
    if isinstance(value, (int, float)) and not value_mentioned(message, float(value)):
        raise UpdateRejected(
            f"I couldn't find {what} ({value:,}) in your message, so I won't change it. "
            f"Please tell me the exact value.")


# ---------------------------------------------------------------------------
# Apply one operation to a plain dict
# ---------------------------------------------------------------------------

def _apply_set(data: dict, path: str, value: Any, message: str) -> None:
    kind = next((k for pattern, k in SETTABLE.items() if fnmatch.fnmatchcase(path, pattern)), None)
    if kind is None:
        raise UpdateRejected(f"I can't change '{path}' from chat yet.")
    if kind == "choice":
        said = parse_choice(message, RISK_KEYWORDS)
        if said != value:
            raise UpdateRejected("Please tell me directly whether you'd sell, hold, or buy more.")
    elif kind == "rate":
        if not isinstance(value, (int, float)):
            raise UpdateRejected("Please tell me the interest rate as a percent, like 6.5%.")
        _require_mentioned(message, round(value * 100, 4), _label(path))
    else:
        _require_mentioned(message, value, _label(path))

    parts = path.split(".")
    if len(parts) == 1:
        data[parts[0]] = value
    elif len(parts) == 2:
        if data.get(parts[0]) is None:
            raise UpdateRejected(f"There's no {parts[0].replace('_', ' ')} set up yet.")
        data[parts[0]][parts[1]] = value
    else:
        coll, ident, fld = parts
        id_key = _LIST_KEYS[coll]
        match = [item for item in data.get(coll) or [] if item[id_key] == ident]
        if not match:
            raise UpdateRejected(f"I couldn't find '{ident}' in your {coll}.")
        match[0][fld] = value


def _apply_add(data: dict, coll: str, item: dict, message: str, numeric_fields: list[str]) -> None:
    for f in numeric_fields:
        if item.get(f) is not None:
            v = item[f]
            # rates are stored as decimals but said as percents ("6.5%")
            shown = round(v * 100, 4) if f in RATE_FIELDS else v
            _require_mentioned(message, shown, f.replace("_", " "))
    if data.get(coll) is None:          # e.g. debts never asked yet
        data[coll] = []
    data[coll].append(item)


def _remove_debt(data: dict, name: str) -> None:
    debts = data.get("debts") or []
    if not any(d["name"] == name for d in debts):
        raise UpdateRejected(f"I couldn't find a debt called '{name}' in your profile.")
    data["debts"] = [d for d in debts if d["name"] != name]


def propose_update(profile: HouseholdProfile, operation: dict, user_message: str,
                   current_year: int) -> Proposal:
    """Validate an LLM-proposed change. Nothing is saved here."""
    data = profile.model_dump(mode="json")
    op = operation.get("op")
    if op == "set":
        _apply_set(data, operation.get("path", ""), operation.get("value"), user_message)
    elif op == "add_goal":
        _apply_add(data, "goals", dict(operation.get("goal") or {}), user_message,
                   ["amount", "target_year", "down_payment_pct", "mortgage_rate",
                    "mortgage_term_years"])
    elif op == "add_expense":
        _apply_add(data, "expenses", dict(operation.get("expense") or {}), user_message,
                   ["yearly_amount", "start_year", "end_year"])
    elif op == "add_debt":
        _apply_add(data, "debts", dict(operation.get("debt") or {}), user_message,
                   ["balance", "rate", "monthly_payment"])
    elif op == "remove_debt":
        _remove_debt(data, str(operation.get("name") or ""))
    else:
        raise UpdateRejected("I can only update a value, add a goal, an expense or a debt, "
                             "or remove a paid-off debt.")

    try:
        new_profile = HouseholdProfile.model_validate(data)
    except ValidationError as e:
        err = e.errors()[0]
        where = ".".join(str(x) for x in err.get("loc", ()))
        raise UpdateRejected(f"That change isn't valid ({where}: {err['msg']}).")

    before = flatten(profile.model_dump(mode="json"))
    after = flatten(new_profile.model_dump(mode="json"))
    changes, lines = [], []
    for path in sorted(set(before) | set(after)):
        old, new = before.get(path), after.get(path)
        if old != new:
            changes.append({"field": path, "old_value": old, "new_value": new})
            lines.append(f"{_label(path)}: {_fmt(path, old)} → {_fmt(path, new)}")
    if not changes:
        raise UpdateRejected("That's already what your profile says.")

    if op == "remove_debt":
        confirmation = f"Remove '{operation.get('name')}' from your debts (paid off)?"
    elif len(lines) == 1:
        confirmation = f"Update {lines[0].replace(': ', ' from ', 1).replace(' → ', ' to ')}?"
    else:
        confirmation = "Make these changes?\n" + "\n".join(f"- {l}" for l in lines)
    return Proposal(new_profile=new_profile, changes=changes, confirmation=confirmation,
                    warnings=new_profile.cross_field_warnings(current_year=current_year),
                    user_message=user_message)


def apply_update(user_id: str, proposal: Proposal,
                 save_profile_fn: Callable, audit_fn: Optional[Callable] = None) -> None:
    """Call ONLY after the user clicked Confirm. user_id comes from the session."""
    save_profile_fn(user_id=user_id, profile=proposal.new_profile,
                    changes=proposal.changes, source="chat")
    if audit_fn is not None:
        audit_fn(user_id, {
            "question": proposal.user_message,
            "final_answer": "Profile updated: " + "; ".join(
                f"{c['field']} {c['old_value']} -> {c['new_value']}" for c in proposal.changes),
            "retries": 0,
        })
