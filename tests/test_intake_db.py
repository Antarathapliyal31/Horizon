"""
Integration test for step 7: intake against the real Supabase project.

Uses TEST USER 2 (test_rls.py uses user 1's household). Reads go through the
user's own session (RLS), writes through horizon_writer. Skipped automatically
when the .env values are missing.

Run: pytest tests/test_intake_db.py -v
"""
from __future__ import annotations

import os

import pytest
from dotenv import load_dotenv

load_dotenv()

_REQUIRED = ["SUPABASE_URL", "SUPABASE_PUBLISHABLE_KEY", "TEST_USER2_EMAIL",
             "TEST_USER2_PASSWORD", "HORIZON_WRITER_DSN"]
pytestmark = pytest.mark.skipif(
    any(not os.getenv(v) for v in _REQUIRED),
    reason="intake DB test skipped: Supabase / writer env vars not set",
)


@pytest.fixture(scope="module")
def user2():
    from supabase import create_client
    client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_PUBLISHABLE_KEY"])
    res = client.auth.sign_in_with_password({"email": os.environ["TEST_USER2_EMAIL"],
                                             "password": os.environ["TEST_USER2_PASSWORD"]})
    yield client, res.user.id          # user_id from the session, never from text
    client.auth.sign_out()


def test_draft_is_saved_and_resumed_through_rls(user2):
    from horizon.db import writer
    from horizon.db.reader import load_household_json
    from horizon.intake.draft import IntakeDraft
    from horizon.intake import wizard

    client, uid = user2
    about = {"m0_name": "Taylor", "m0_age": 40, "m0_income": 120000.0,
             "m0_retirement_age": 65, "marital_status": "single"}
    writer.save_draft(uid, IntakeDraft(answers=about),
                      [{"field": "m0_name", "old_value": None, "new_value": "Taylor"}])
    stored = load_household_json(client, uid)
    assert stored == {"draft": {"answers": about}}
    assert wizard.next_step(stored, 2026).page.id == "savings"   # resumes at the next page


def test_full_intake_saves_a_profile_through_rls(user2):
    from horizon.db.reader import load_household_json
    from horizon.intake.service import IntakeService
    from models.profile import HouseholdProfile

    client, uid = user2
    svc = IntakeService(client, uid, current_year=2026)
    # start fresh for this user by saving an empty draft
    from horizon.db import writer
    from horizon.intake.draft import IntakeDraft
    writer.save_draft(uid, IntakeDraft(answers={}), [])

    pages = [
        ("about_you", {"m0_name": "Taylor", "m0_age": 40, "m0_income": 120000,
                       "m0_retirement_age": 65, "marital_status": "single"}),
        ("savings", {"cash_savings": 10000, "brokerage": 5000, "pretax_401k": 50000, "roth": 0}),
        ("k401", {"k401_employee_pct": 6, "k401_match_cap_pct": 4}),
        ("spending", {"rent_monthly": 2000, "other_expenses": 20000, "has_debts": "no", "has_goals": "no"}),
        ("retirement", {"retirement_spending_goal": 50000, "risk_tolerance": "balanced",
                        "surplus_saved_pct": 30}),
    ]
    for page_id, values in pages:
        result = svc.submit(page_id, values)
        assert not result.errors, (page_id, result.errors)
    assert result.status == "complete"

    stored = load_household_json(client, uid)
    profile = HouseholdProfile.model_validate(stored)
    assert profile.members[0].name == "Taylor"
    assert profile.risk_tolerance == "balanced"
