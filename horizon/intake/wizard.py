"""
horizon/intake/wizard.py — the intake check as a step-by-step form (pure logic, no database).

New customer: a short wizard, one page at a time ("About you" -> "Savings" -> ...).
  Next  -> check every box on the page with the Pydantic rules -> if all valid,
           save the answers as a draft and show the next page; if not, show a
           one-sentence message under each wrong box and save NOTHING.
  Back  -> show an earlier page with its saved answers filled in.
  Last page valid -> build the full HouseholdProfile, validate it, save it.

Returning customer (a saved profile with gaps): one small page with only the
missing boxes, e.g. just "risk tolerance". Profiles saved before debts existed get
"Do you have any loans or debts?"; answering Yes adds the debt boxes to that page.

Two modes, decided by what is stored in households.profile:
  - "draft":   {} (new customer) or {"draft": {"answers": {...}}}
  - "profile": a saved HouseholdProfile

These functions never touch Supabase. They return a SaveAction, and
service.py carries it out through the writer. The UI (step 12) only draws
what PageView describes; it never decides what is valid.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Union

from pydantic import ValidationError

from horizon.intake.draft import IntakeDraft
from horizon.intake.fields import (
    DEBT_FIELD_IDS, FIELD_BY_ID, GAP_FIELDS, PAGE_BY_ID, Field, FieldError, Page,
    applicable_pages, build_profile, cross_field_errors, debt_errors, debts_from_answers, prune,
)
from models.profile import HouseholdProfile

GAPS_PAGE_ID = "gaps"
FORM_ERROR = "_form"          # an error that belongs to the whole page, not one box


@dataclass
class SaveAction:
    kind: Literal["draft", "profile"]
    changes: list[dict]
    draft: Optional[IntakeDraft] = None
    profile: Optional[HouseholdProfile] = None
    source: str = "intake"


@dataclass
class FieldView:
    id: str
    label: str
    kind: str                                   # text | int | year | money | percent | choice
    options: list[tuple[str, str]]              # dropdowns only: (value, label)
    help: str
    value: Any = None                           # pre-filled value, if any
    group: str = ""                             # same group -> drawn on one row


@dataclass
class PageView:
    id: str
    title: str
    fields: list[FieldView]
    number: int                                 # "Step 3 of 6"
    total: int
    can_go_back: bool
    is_last: bool
    back_to: Optional[str] = None               # page id the Back button opens


@dataclass
class WizardResult:
    status: Literal["page", "complete"]
    page: Optional[PageView] = None
    errors: dict[str, str] = field(default_factory=dict)   # field id -> one sentence
    profile: Optional[HouseholdProfile] = None
    warnings: list[str] = field(default_factory=list)
    save: Optional[SaveAction] = None           # what the service must write


# ---------------------------------------------------------------------------
# Reading what's stored
# ---------------------------------------------------------------------------

def parse_stored(stored: Optional[dict]) -> tuple[str, Union[dict, HouseholdProfile]]:
    if not stored:
        return "draft", {}
    if "draft" in stored:
        answers = dict(stored["draft"].get("answers", {}))
        # Ignore keys from an older version of the form (e.g. the chat intake).
        return "draft", {k: v for k, v in answers.items() if k in FIELD_BY_ID}
    return "profile", HouseholdProfile.model_validate(stored)


def _gaps(profile: HouseholdProfile) -> list[str]:
    return [fid for fid, attr in GAP_FIELDS.items() if getattr(profile, attr) is None]


def _first_incomplete(answers: dict) -> Optional[Page]:
    for page in applicable_pages(answers):
        if any(fid not in answers for fid in page.required_ids):
            return page
    return None


# ---------------------------------------------------------------------------
# Building what the UI draws
# ---------------------------------------------------------------------------

def _field_view(f: Field, answers: dict, value: Any) -> FieldView:
    if value is None and f.id not in answers:
        value = f.default                       # e.g. a 30-year mortgage, pre-filled
    return FieldView(f.id, f.label(answers), f.kind, list(f.options), f.help, value, f.group)


def _page_view(page: Page, answers: dict, values: Optional[dict] = None) -> PageView:
    values = answers if values is None else values
    pages = applicable_pages(answers)
    ids = [p.id for p in pages]
    n = ids.index(page.id) + 1
    return PageView(page.id, page.title,
                    [_field_view(f, answers, values.get(f.id)) for f in page.fields],
                    number=n, total=len(pages), can_go_back=n > 1, is_last=n == len(pages),
                    back_to=ids[n - 2] if n > 1 else None)


def _gap_field_ids(gap_ids: list[str], values: dict) -> list[str]:
    """The gap boxes, plus the debt boxes once the user answered Yes to debts."""
    ids = list(gap_ids)
    if "has_debts" in gap_ids and values.get("has_debts") == "yes":
        ids += DEBT_FIELD_IDS
    return ids


def _gaps_view(gap_ids: list[str], values: Optional[dict] = None) -> PageView:
    values = values or {}
    fields = [_field_view(FIELD_BY_ID[g], {}, values.get(g))
              for g in _gap_field_ids(gap_ids, values)]
    return PageView(GAPS_PAGE_ID, "A few details are missing", fields,
                    number=1, total=1, can_go_back=False, is_last=True)


def _complete(profile: HouseholdProfile, current_year: int,
              save: Optional[SaveAction] = None) -> WizardResult:
    return WizardResult("complete", profile=profile, save=save,
                        warnings=profile.cross_field_warnings(current_year=current_year))


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def next_step(stored: Optional[dict], current_year: int) -> WizardResult:
    """What to show now: the page to fill in, or 'complete' with the profile."""
    mode, data = parse_stored(stored)
    if mode == "profile":
        gaps = _gaps(data)
        return WizardResult("page", page=_gaps_view(gaps)) if gaps else _complete(data, current_year)
    page = _first_incomplete(data)
    if page is None:      # answers complete but never assembled (shouldn't normally happen)
        return _complete(build_profile(data, current_year), current_year)
    return WizardResult("page", page=_page_view(page, data))


def view_page(stored: Optional[dict], page_id: str, current_year: int) -> WizardResult:
    """The Back button: show an earlier page with its saved answers filled in.
    Pages the user hasn't reached yet can't be opened."""
    mode, answers = parse_stored(stored)
    if mode == "profile":
        return next_step(stored, current_year)
    reachable = _reachable_ids(answers)
    if page_id not in reachable:
        return next_step(stored, current_year)
    return WizardResult("page", page=_page_view(PAGE_BY_ID[page_id], answers))


def _reachable_ids(answers: dict) -> list[str]:
    """Every applicable page up to and including the first unfinished one."""
    ids = []
    for page in applicable_pages(answers):
        ids.append(page.id)
        if any(fid not in answers for fid in page.required_ids):
            break
    return ids


def _validate_fields(fields: list[Field], values: dict) -> tuple[dict, dict]:
    valid, errors = {}, {}
    for f in fields:
        try:
            valid[f.id] = f.validate(values.get(f.id))
        except FieldError as e:
            errors[f.id] = str(e)
    return valid, errors


def submit_page(stored: Optional[dict], page_id: str, values: dict,
                current_year: int) -> WizardResult:
    """The Next / Finish button: check the page, and say what to save and show next."""
    mode, data = parse_stored(stored)
    if mode == "profile":
        return _submit_gaps(data, page_id, values, current_year)

    answers: dict = data
    if page_id not in PAGE_BY_ID or page_id not in _reachable_ids(answers):
        result = next_step(stored, current_year)
        result.errors = {FORM_ERROR: "Please finish the earlier steps first."}
        return result
    page = PAGE_BY_ID[page_id]

    valid, errors = _validate_fields(list(page.fields), values)
    trial = {**answers, **valid}
    if not errors:
        for fid, msg in cross_field_errors(trial).items():
            if fid in page.field_ids:
                errors[fid] = msg
            elif fid == "m1_name" and "m0_name" in page.field_ids:
                errors["m0_name"] = "Please enter a first name that's different from your partner's."
    if errors:                       # nothing is saved; boxes keep what the user typed
        return WizardResult("page", page=_page_view(page, answers, values), errors=errors)

    trial = prune(trial)             # e.g. switching to "Just me" drops the partner page
    changes = [{"field": fid, "old_value": answers.get(fid), "new_value": v}
               for fid, v in valid.items() if answers.get(fid) != v]

    pages = applicable_pages(trial)
    ids = [p.id for p in pages]
    following = pages[ids.index(page_id) + 1] if ids.index(page_id) + 1 < len(pages) else None
    unfinished = _first_incomplete(trial)
    draft_save = SaveAction("draft", draft=IntakeDraft(answers=trial), changes=changes)

    if following is not None:
        return WizardResult("page", page=_page_view(following, trial), save=draft_save)
    if unfinished is not None:
        return WizardResult("page", page=_page_view(unfinished, trial), save=draft_save)
    try:
        profile = build_profile(trial, current_year)
    except ValidationError:
        return WizardResult("page", page=_page_view(page, answers, values),
                            errors={FORM_ERROR: "Some answers don't fit together. Please review them."})
    return _complete(profile, current_year,
                     save=SaveAction("profile", profile=profile, changes=changes))


def _submit_gaps(profile: HouseholdProfile, page_id: str, values: dict,
                 current_year: int) -> WizardResult:
    gaps = _gaps(profile)
    if not gaps:
        return _complete(profile, current_year)
    if page_id != GAPS_PAGE_ID:
        return WizardResult("page", page=_gaps_view(gaps),
                            errors={FORM_ERROR: "Please fill in the missing details."})
    valid, errors = _validate_fields([FIELD_BY_ID[g] for g in gaps], values)
    if errors:
        return WizardResult("page", page=_gaps_view(gaps, values), errors=errors)
    if valid.get("has_debts") == "yes":
        if not any(fid in values for fid in DEBT_FIELD_IDS):
            # first time Yes is chosen: show the same page again with the debt boxes added
            return WizardResult("page", page=_gaps_view(gaps, values))
        debt_valid, errors = _validate_fields([FIELD_BY_ID[f] for f in DEBT_FIELD_IDS], values)
        errors = errors or debt_errors(debt_valid)
        if errors:
            return WizardResult("page", page=_gaps_view(gaps, values), errors=errors)
        valid.update(debt_valid)

    fields = {}
    for g in gaps:
        if g == "has_debts":
            fields["debts"] = [d.model_dump() for d in debts_from_answers(valid)]
        else:
            fields[GAP_FIELDS[g]] = valid[g]
    updated = HouseholdProfile.model_validate({**profile.model_dump(), **fields})
    changes = [{"field": k, "old_value": None, "new_value": v} for k, v in fields.items()]
    return _complete(updated, current_year,
                     save=SaveAction("profile", profile=updated, changes=changes))
