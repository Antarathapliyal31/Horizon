"""
Unit tests for step 7: the intake wizard and profile updates (no database).
The Supabase-backed parts are covered in tests/test_intake_db.py.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from horizon.intake import wizard
from horizon.intake.draft import IntakeDraft
from horizon.intake.fields import FIELD_BY_ID, PAGES
from horizon.intake.parsing import RISK_KEYWORDS, money_values_in, parse_choice, value_mentioned
from horizon.intake.service import IntakeService
from horizon.intake.updates import UpdateRejected, apply_update, propose_update
from horizon.intake.wizard import FORM_ERROR, GAPS_PAGE_ID
from tests.test_finance_tools import _family

YEAR = 2026

ABOUT_SAM = {"m0_name": "Sam", "m0_age": 36, "m0_income": 185000,
             "m0_retirement_age": 60, "marital_status": "married"}
PARTNER = {"m1_name": "Riya", "m1_age": 30, "m1_income": 0, "m1_retirement_age": 55}
SAVINGS = {"cash_savings": 65000, "brokerage": 18000, "pretax_401k": 80000, "roth": 0}
K401 = {"k401_employee_pct": 7, "k401_match_cap_pct": 3.5}
SPENDING = {"rent_monthly": 2550, "other_expenses": 25000, "has_debts": "no", "has_goals": "no"}
RETIREMENT = {"retirement_spending_goal": 60000, "risk_tolerance": "balanced",
              "surplus_saved_pct": 50}
MARRIED_PAGES = [("about_you", ABOUT_SAM), ("partner", PARTNER), ("savings", SAVINGS),
                 ("k401", K401), ("spending", SPENDING), ("retirement", RETIREMENT)]


def _store(result, stored):
    """What the service would have saved after this step."""
    if result.save is None:
        return stored
    if result.save.kind == "draft":
        return result.save.draft.to_stored_json()
    return result.save.profile.model_dump(mode="json")


def _run(pages, stored=None):
    stored = stored or {}
    result = None
    for page_id, values in pages:
        result = wizard.submit_page(stored, page_id, values, YEAR)
        assert not result.errors, (page_id, result.errors)
        stored = _store(result, stored)
    return result, stored


# ---------------------------------------------------------------------------
# Text checks still used by chat updates
# ---------------------------------------------------------------------------

def test_parse_choice_and_value_mentioned():
    assert parse_choice("I'd probably buy more", RISK_KEYWORDS) == "aggressive"
    assert parse_choice("sell everything", RISK_KEYWORDS) == "conservative"
    assert parse_choice("hold", RISK_KEYWORDS) == "balanced"
    assert value_mentioned("I make $200K now", 200_000)
    assert not value_mentioned("I got a raise", 200_000)
    assert money_values_in("house for 900k in 2029") == [900_000, 2029]


# ---------------------------------------------------------------------------
# The form itself
# ---------------------------------------------------------------------------

def test_every_field_has_an_input_type_and_dropdowns_have_options():
    for page in PAGES:
        for f in page.fields:
            assert f.kind in {"text", "int", "year", "money", "percent", "choice"}
            if f.kind == "choice":
                assert f.options


def test_marital_status_is_last_on_the_first_page():
    about = PAGES[0]
    assert about.id == "about_you"
    assert about.field_ids[0] == "m0_name"
    assert about.field_ids[-1] == "marital_status"


# ---------------------------------------------------------------------------
# New customer
# ---------------------------------------------------------------------------

def test_new_customer_sees_page_one():
    result = wizard.next_step({}, YEAR)
    assert result.status == "page"
    assert result.page.id == "about_you" and result.page.number == 1
    assert not result.page.can_go_back
    assert [f.id for f in result.page.fields] == PAGES[0].field_ids


def test_full_married_wizard_builds_a_valid_profile():
    result, stored = _run(MARRIED_PAGES)
    assert result.status == "complete"
    p = result.profile
    assert [m.name for m in p.members] == ["Sam", "Riya"]
    assert p.risk_tolerance == "balanced"
    rent = next(e for e in p.expenses if e.name == "Rent")
    assert rent.yearly_amount == 2550 * 12                  # monthly box -> yearly expense
    assert p.contributions[0].employer_match_cap_pct == 3.5
    assert result.save.kind == "profile"


def test_progress_counts_six_pages_when_married():
    stored = {}
    result = wizard.submit_page(stored, "about_you", ABOUT_SAM, YEAR)
    assert result.page.id == "partner"
    assert (result.page.number, result.page.total) == (2, 6)


def test_single_person_skips_partner_page():
    single = {**ABOUT_SAM, "marital_status": "single"}
    result = wizard.submit_page({}, "about_you", single, YEAR)
    assert result.page.id == "savings"
    assert (result.page.number, result.page.total) == (2, 5)


def test_not_working_skips_401k_page():
    pages = [("about_you", {**ABOUT_SAM, "marital_status": "single", "m0_income": 0}),
             ("savings", SAVINGS), ("spending", SPENDING), ("retirement", RETIREMENT)]
    result, _ = _run(pages)
    assert result.status == "complete"
    assert result.profile.contributions == []


def test_each_valid_page_is_saved_as_a_draft():
    result = wizard.submit_page({}, "about_you", ABOUT_SAM, YEAR)
    assert result.save.kind == "draft"
    assert result.save.draft.answers["m0_name"] == "Sam"
    assert {c["field"] for c in result.save.changes} == set(ABOUT_SAM)


def test_resume_from_saved_draft():
    _, stored = _run(MARRIED_PAGES[:3])
    result = wizard.next_step(stored, YEAR)
    assert result.page.id == "k401"


def test_invalid_box_shows_message_and_saves_nothing():
    bad = {**ABOUT_SAM, "m0_age": 12}
    result = wizard.submit_page({}, "about_you", bad, YEAR)
    assert result.save is None
    assert result.page.id == "about_you"
    assert set(result.errors) == {"m0_age"}
    assert "18 and 100" in result.errors["m0_age"]
    typed = {f.id: f.value for f in result.page.fields}
    assert typed["m0_age"] == 12 and typed["m0_name"] == "Sam"   # boxes keep what was typed


def test_several_wrong_boxes_all_get_messages():
    bad = {"m0_name": "  ", "m0_age": 40, "m0_income": -5, "m0_retirement_age": 65}
    result = wizard.submit_page({}, "about_you", bad, YEAR)
    assert set(result.errors) == {"m0_name", "m0_income", "marital_status"}


def test_retirement_age_not_after_current_age_is_rejected():
    result = wizard.submit_page({}, "about_you", {**ABOUT_SAM, "m0_retirement_age": 30}, YEAR)
    assert set(result.errors) == {"m0_retirement_age"}
    assert result.save is None


def test_partner_cannot_have_same_name():
    _, stored = _run(MARRIED_PAGES[:1])
    result = wizard.submit_page(stored, "partner", {**PARTNER, "m1_name": "sam"}, YEAR)
    assert set(result.errors) == {"m1_name"}


def test_dropdown_only_accepts_listed_options():
    result = wizard.submit_page({}, "about_you", {**ABOUT_SAM, "marital_status": "it's complicated"}, YEAR)
    assert set(result.errors) == {"marital_status"}
    assert FIELD_BY_ID["risk_tolerance"].options[1] == ("balanced", "Hold and wait")


def test_whole_numbers_only_for_ages():
    result = wizard.submit_page({}, "about_you", {**ABOUT_SAM, "m0_age": 36.5}, YEAR)
    assert set(result.errors) == {"m0_age"}
    ok = wizard.submit_page({}, "about_you", {**ABOUT_SAM, "m0_age": 36.0}, YEAR)
    assert not ok.errors and ok.save.draft.answers["m0_age"] == 36


def test_cannot_skip_ahead():
    result = wizard.submit_page({}, "retirement", RETIREMENT, YEAR)
    assert result.save is None
    assert FORM_ERROR in result.errors
    assert result.page.id == "about_you"


def test_back_shows_saved_answers_and_saves_nothing():
    _, stored = _run(MARRIED_PAGES[:2])
    result = wizard.view_page(stored, "about_you", YEAR)
    assert result.save is None
    values = {f.id: f.value for f in result.page.fields}
    assert values["m0_name"] == "Sam" and values["marital_status"] == "married"
    assert wizard.view_page(stored, "retirement", YEAR).page.id == "savings"   # not reached yet


def test_switching_to_single_drops_partner_answers():
    _, stored = _run(MARRIED_PAGES[:2])
    result = wizard.submit_page(stored, "about_you", {**ABOUT_SAM, "marital_status": "single"}, YEAR)
    answers = result.save.draft.answers
    assert "m1_name" not in answers
    assert result.page.id == "savings"


def test_editing_an_earlier_page_walks_forward_again():
    _, stored = _run(MARRIED_PAGES[:4])
    result = wizard.submit_page(stored, "about_you", {**ABOUT_SAM, "m0_income": 190000}, YEAR)
    assert result.page.id == "partner"                     # next page, pre-filled
    assert {f.id: f.value for f in result.page.fields}["m1_name"] == "Riya"
    assert result.save.changes == [{"field": "m0_income", "old_value": 185000.0,
                                    "new_value": 190000.0}]


def test_old_chat_intake_keys_in_a_stored_draft_are_ignored():
    stored = {"draft": {"answers": {"m0_name": "Sam", "rent": 30600}}}
    mode, answers = wizard.parse_stored(stored)
    assert answers == {"m0_name": "Sam"}


# ---------------------------------------------------------------------------
# Returning customer: only the gaps
# ---------------------------------------------------------------------------

def test_returning_customer_sees_only_the_gaps():
    stored = _family(risk_tolerance=None).model_dump(mode="json")
    result = wizard.next_step(stored, YEAR)
    assert result.page.id == GAPS_PAGE_ID
    assert [f.id for f in result.page.fields] == ["risk_tolerance"]

    bad = wizard.submit_page(stored, GAPS_PAGE_ID, {"risk_tolerance": "yolo"}, YEAR)
    assert bad.save is None and "risk_tolerance" in bad.errors

    done = wizard.submit_page(stored, GAPS_PAGE_ID, {"risk_tolerance": "aggressive"}, YEAR)
    assert done.status == "complete"
    assert done.profile.risk_tolerance == "aggressive"
    assert done.save.kind == "profile"
    assert done.save.changes == [{"field": "risk_tolerance", "old_value": None,
                                  "new_value": "aggressive"}]


def test_complete_profile_needs_nothing():
    stored = _family().model_dump(mode="json")
    result = wizard.next_step(stored, YEAR)
    assert result.status == "complete"
    assert result.save is None


# ---------------------------------------------------------------------------
# Draft validation
# ---------------------------------------------------------------------------

def test_draft_rejects_invalid_values_and_unknown_keys():
    with pytest.raises(ValidationError):
        IntakeDraft(answers={"m0_age": 10})
    with pytest.raises(ValidationError):
        IntakeDraft(answers={"favorite_color": "blue"})
    with pytest.raises(ValidationError):
        IntakeDraft(answers={"m0_name": "Sam", "m0_age": 40, "m0_income": 1,
                             "m0_retirement_age": 35})
    assert IntakeDraft(answers={"m0_age": 40}).to_stored_json() == {"draft": {"answers": {"m0_age": 40}}}


# ---------------------------------------------------------------------------
# Service: calls the right writer function with the session user's id
# ---------------------------------------------------------------------------

class _FakeStore:
    def __init__(self):
        self.stored, self.calls = {}, []

    def load(self, client, user_id):
        return self.stored

    def save_draft(self, user_id, draft, changes, source):
        self.calls.append(("draft", user_id, source))
        self.stored = draft.to_stored_json()

    def save_profile(self, user_id, profile, changes, source):
        self.calls.append(("profile", user_id, source))
        self.stored = profile.model_dump(mode="json")


UID = "e7e2e1f3-eb3c-4f66-bfac-ac059dfa4473"


def _svc(store):
    return IntakeService(client=None, user_id=UID, save_profile_fn=store.save_profile,
                         save_draft_fn=store.save_draft, load_fn=store.load, current_year=YEAR)


def test_service_saves_one_draft_per_page_then_profile():
    store = _FakeStore()
    svc = _svc(store)
    assert svc.current().page.id == "about_you"
    for page_id, values in MARRIED_PAGES:
        result = svc.submit(page_id, values)
    assert result.status == "complete"
    assert store.calls[0] == ("draft", UID, "intake")
    assert store.calls[-1] == ("profile", UID, "intake")
    assert len(store.calls) == len(MARRIED_PAGES)            # one save per valid page


def test_service_saves_nothing_on_bad_page_and_back_saves_nothing():
    store = _FakeStore()
    svc = _svc(store)
    svc.submit("about_you", ABOUT_SAM)
    svc.submit("partner", {**PARTNER, "m1_age": 12})          # invalid age
    assert len(store.calls) == 1
    assert svc.back("about_you").page.id == "about_you"
    assert len(store.calls) == 1


# ---------------------------------------------------------------------------
# Profile updates from chat
# ---------------------------------------------------------------------------

def test_raise_update_builds_confirmation():
    p = propose_update(_family(), {"op": "set", "path": "members.Sam.annual_income",
                                   "value": 200000}, "I got a raise, I make $200K now", YEAR)
    assert p.confirmation == "Update Sam's annual income from $185,000 to $200,000?"
    assert p.changes == [{"field": "members.Sam.annual_income",
                          "old_value": 185000.0, "new_value": 200000.0}]
    assert p.new_profile.members[0].annual_income == 200_000


def test_update_rejected_when_value_not_in_message():
    with pytest.raises(UpdateRejected):
        propose_update(_family(), {"op": "set", "path": "members.Sam.annual_income",
                                   "value": 250000}, "I got a raise!", YEAR)


def test_update_rejected_when_invalid():
    with pytest.raises(UpdateRejected):
        propose_update(_family(), {"op": "set", "path": "members.Sam.retirement_age",
                                   "value": 30}, "I want to retire at 30", YEAR)


def test_update_rejected_for_paths_not_on_allowlist():
    with pytest.raises(UpdateRejected):
        propose_update(_family(), {"op": "set", "path": "marital_status", "value": "single"},
                       "I'm single now", YEAR)
    with pytest.raises(UpdateRejected):
        propose_update(_family(), {"op": "drop_table"}, "do it", YEAR)


def test_risk_update_requires_the_user_to_say_it():
    ok = propose_update(_family(), {"op": "set", "path": "risk_tolerance", "value": "aggressive"},
                        "Honestly I'd buy more if it dropped", YEAR)
    assert ok.new_profile.risk_tolerance == "aggressive"
    with pytest.raises(UpdateRejected):
        propose_update(_family(), {"op": "set", "path": "risk_tolerance", "value": "aggressive"},
                       "change my risk", YEAR)


def test_adding_house_goal_ends_rent_and_says_so():
    base = _family(goals=[])
    p = propose_update(base, {"op": "add_goal", "goal": {
        "name": "Condo", "type": "house", "target_year": 2030, "amount": 700000,
        "down_payment_pct": 20, "mortgage_rate": 0.065, "mortgage_term_years": 30}},
        "We want to buy a 700k condo in 2030, 20% down, 6.5% rate, 30 years", YEAR)
    fields = {c["field"] for c in p.changes}
    assert "expenses.Rent.end_year" in fields                  # rent rule kicked in
    assert "goals.Condo.amount" in fields
    assert p.confirmation.startswith("Make these changes?")


def test_apply_update_saves_with_session_user_and_chat_source():
    calls = {}

    def fake_save(user_id, profile, changes, source):
        calls.update(user_id=user_id, source=source, changes=changes)

    audits = []
    p = propose_update(_family(), {"op": "set", "path": "retirement_spending_goal",
                                   "value": 55000}, "what if we spend 55k instead? save it", YEAR)
    apply_update("e7e2e1f3-eb3c-4f66-bfac-ac059dfa4473", p, fake_save,
                 audit_fn=lambda uid, entry: audits.append(entry))
    assert calls["source"] == "chat"
    assert calls["changes"][0]["new_value"] == 55000.0
    assert "retirement_spending_goal" in audits[0]["final_answer"]
