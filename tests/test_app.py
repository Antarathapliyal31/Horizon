"""
Step 12: the Streamlit screens, run headless with streamlit.testing.v1.AppTest and
fake services (no Supabase, no Anthropic). Checks the flow a user clicks through:
login -> wizard -> main page (chat, Confirm, dashboard, sliders).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from horizon.intake.service import IntakeService  # noqa: E402
from horizon.ui.services import AuthError, Services  # noqa: E402
from tests.test_finance_tools import _family  # noqa: E402

UID = "e7e2e1f3-eb3c-4f66-bfac-ac059dfa4473"


class Fake:
    def __init__(self, stored=None, turn_out=None):
        self.stored = {} if stored is None else stored
        self.turns, self.updates = [], []
        self.turn_out = turn_out or {}

    # intake persistence
    def load(self, client, uid):
        return self.stored

    def save_draft(self, user_id, draft, changes, source):
        self.stored = draft.to_stored_json()

    def save_profile(self, user_id, profile, changes, source):
        self.stored = profile.model_dump(mode="json")

    def run_turn(self, uid, tid, message, on_step=None):
        self.turns.append((uid, tid, message))
        if on_step:
            on_step("guardrail", {})
            on_step("plan", {"requested_tools": ["tax_strategies"]})
        return {"answer": "Here's what I found.", "question": message, "route": "advisor",
                "tool_results": {"balance_sheet": {}}, "llm_calls": 2,
                "compliance": [{"attempt": 1, "decision": "pass", "issues": [], "swaps": []}],
                "pending_update": None, "trace_id": None, **self.turn_out}

    def services(self) -> Services:
        def sign_in(email, password):
            if password != "pw":
                raise AuthError("Wrong email or password.")
            return UID
        return Services(
            sign_in=sign_in, sign_up=sign_in, sign_out=lambda: None,
            intake=lambda uid: IntakeService(None, uid, save_profile_fn=self.save_profile,
                                             save_draft_fn=self.save_draft, load_fn=self.load,
                                             current_year=2026),
            run_turn=self.run_turn, load_history=lambda uid, tid: [],
            latest_thread=lambda uid: None,
            apply_update=lambda uid, p: self.updates.append((uid, p)),
            trace_url=lambda t: None, current_year=2026)


def _app(fake: Fake, logged_in=True) -> AppTest:
    at = AppTest.from_file("../app.py", default_timeout=60)
    at.session_state["services"] = fake.services()
    if logged_in:
        at.session_state["user_id"] = UID
        at.session_state["email"] = "sam@example.com"
    return at.run()


def _form_title(at):
    """The wizard's page title (the chat column has its own 'Chat' subheader)."""
    return next(h.value for h in at.subheader if h.value != "Chat")


def _button(at, label):
    return next(b for b in at.button if b.label == label)


# ---------------------------------------------------------------------------
# Login
# ---------------------------------------------------------------------------

def test_login_page_and_wrong_password():
    at = _app(Fake(), logged_in=False)
    assert not at.exception
    assert at.title[0].value == "Horizon"
    at.text_input(key="login_email").input("sam@example.com")
    at.text_input(key="login_password").input("nope")
    _button(at, "Log in").click().run()
    assert at.error[0].value == "Wrong email or password."
    assert "user_id" not in at.session_state


def test_login_sets_user_from_auth_and_opens_the_wizard():
    at = _app(Fake(), logged_in=False)
    at.text_input(key="login_email").input("sam@example.com")
    at.text_input(key="login_password").input("pw")
    _button(at, "Log in").click().run()
    assert at.session_state["user_id"] == UID
    assert _form_title(at) == "About you"


# ---------------------------------------------------------------------------
# Wizard
# ---------------------------------------------------------------------------

def _fill_about_you(at, age=36):
    at.text_input(key="w-about_you-m0_name").input("Sam")
    at.number_input(key="w-about_you-m0_age").set_value(age)
    at.number_input(key="w-about_you-m0_income").set_value(185000)
    at.number_input(key="w-about_you-m0_retirement_age").set_value(60)
    at.selectbox(key="w-about_you-marital_status").set_value("single")


def test_wizard_shows_errors_under_the_box_and_saves_nothing():
    fake = Fake()
    at = _app(fake)
    _fill_about_you(at, age=12)
    _button(at, "Next").click().run()
    assert not at.exception
    assert any("18 and 100" in c.value for c in at.caption)
    assert fake.stored == {}


def test_wizard_next_saves_a_draft_and_shows_the_next_page():
    fake = Fake()
    at = _app(fake)
    assert "Step 1 of" in at.get("progress")[0].proto.text
    _fill_about_you(at)
    _button(at, "Next").click().run()
    assert _form_title(at) == "Savings"           # single: no partner page
    assert fake.stored["draft"]["answers"]["m0_name"] == "Sam"


def test_debts_page_draws_each_debt_on_one_row_and_saves():
    from tests.test_intake import SAVINGS
    answers = {"m0_name": "Sam", "m0_age": 36, "m0_income": 185000.0, "m0_retirement_age": 60,
               "marital_status": "single", **SAVINGS, "k401_employee_pct": 7.0,
               "k401_match_cap_pct": 3.5, "rent_monthly": 0.0, "other_expenses": 30000.0, "has_goals": "no",
               "has_debts": "yes"}
    fake = Fake(stored={"draft": {"answers": answers}})
    at = _app(fake)
    assert not at.exception
    assert _form_title(at) == "Your debts"
    assert len(at.columns) >= 12                         # 4 debts x 3 boxes (+ buttons)
    for fid in ("mortgage", "student_loan", "credit_card"):
        for part in ("balance", "payment", "rate"):
            at.number_input(key=f"w-debts-{fid}_{part}").set_value(0)
    at.number_input(key="w-debts-car_loan_balance").set_value(20000)
    at.number_input(key="w-debts-car_loan_payment").set_value(500)
    at.number_input(key="w-debts-car_loan_rate").set_value(7.0)
    _button(at, "Next").click().run()
    assert not at.exception
    assert _form_title(at) == "Retirement goals"
    assert fake.stored["draft"]["answers"]["car_loan_balance"] == 20000


def test_old_profile_is_asked_about_debts_on_login():
    fake = Fake(stored=_family(debts=None).model_dump(mode="json"))
    at = _app(fake)
    assert _form_title(at) == "A few details are missing"
    at.selectbox(key="w-gaps-has_debts").set_value("no")
    _button(at, "Finish").click().run()
    assert not at.exception
    assert fake.stored["debts"] == []


def test_your_profile_opens_its_own_page_from_the_sidebar():
    from models.profile import Debt
    car = Debt(name="Car loan", type="car_loan", balance=20000, rate=0.07, monthly_payment=500)
    fake = Fake(stored=_family(debts=[car]).model_dump(mode="json"))
    at = _app(fake)
    assert not at.exception
    assert any("Net worth:" in c.value and "home value not entered" in c.value for c in at.caption)
    _button(at, "Your profile").click().run()
    assert not at.exception
    assert "Your profile" in [t.value for t in at.title]
    titles = [h.value for h in at.subheader]
    for t in ("People", "Accounts", "Debts", "Goals", "Retirement plan"):
        assert t in titles
    assert "Chat" not in titles                          # a page of its own
    _button(at, "Back to chat").click().run()
    assert "Chat" in [h.value for h in at.subheader]


def test_profile_page_lists_recent_changes():
    from dataclasses import replace
    fake = Fake(stored=_family().model_dump(mode="json"))
    at = AppTest.from_file("../app.py", default_timeout=60)
    at.session_state["services"] = replace(fake.services(), load_changes=lambda uid: [
        {"created_at": "2026-12-06T05:00:00Z", "source": "chat",
         "field": "members.Sam.annual_income", "old_value": "185000", "new_value": "200000"}])
    at.session_state["user_id"] = UID
    at.run()
    _button(at, "Your profile").click().run()
    assert not at.exception
    assert "Recent changes" in [h.value for h in at.subheader]
    assert any("Download my plan" in str(e.proto) for e in at.get("download_button"))
    table = at.dataframe[-1].value
    assert list(table["What changed"]) == ["Sam's annual income"]
    assert list(table["How"]) == ["Chat (confirmed)"]


def test_suggested_questions_send_a_message():
    at, fake = _main()
    assert [b.label for b in at.sidebar.button][-2:] == ["New chat", "Sign out"]   # at the bottom
    assert any("We want to buy a" in c.value for c in at.caption)
    _button(at, "› Are we on track for retirement?").click().run()
    assert not at.exception
    assert fake.turns[-1][2] == "Are we on track for retirement?"


def test_assumptions_are_folded_in_chat_answers():
    answer = ("About 60%.\n\n**Things to watch**\nWatch y.\n\n**Assumptions**\n"
              "- Stock return: 7% a year (conservative)\n\n_Horizon is an educational tool._")
    at, fake = _main(turn_out={"answer": answer})
    at.chat_input(key="chat_input").set_value("Are we on track?").run()
    assert not at.exception
    assert "Assumptions" in [e.label for e in at.expander]
    assert not any("**Assumptions**" in m.value for m in at.markdown)


def test_goals_page_draws_and_saves():
    from tests.test_intake import SAVINGS
    answers = {"m0_name": "Sam", "m0_age": 36, "m0_income": 185000.0, "m0_retirement_age": 60,
               "marital_status": "single", **SAVINGS, "k401_employee_pct": 7.0,
               "k401_match_cap_pct": 3.5, "rent_monthly": 2000.0, "other_expenses": 30000.0,
               "has_debts": "no", "has_goals": "yes"}
    fake = Fake(stored={"draft": {"answers": answers}})
    at = _app(fake)
    assert not at.exception and _form_title(at) == "Your goals"
    assert at.number_input(key="w-goals-house_term").value == 30          # pre-filled
    at.number_input(key="w-goals-house_amount").set_value(600000)
    at.number_input(key="w-goals-house_year").set_value(2030)
    at.number_input(key="w-goals-college_amount").set_value(0)
    at.number_input(key="w-goals-car_amount").set_value(0)
    _button(at, "Next").click().run()
    assert not at.exception and _form_title(at) == "Retirement goals"
    assert fake.stored["draft"]["answers"]["house_year"] == 2030


def test_chat_works_while_the_profile_is_incomplete():
    """A new user can write before finishing the form: every message still goes through
    the guardrail (crisis / hardship replies); planning questions get 'finish your profile'."""
    fake = Fake(turn_out={"route": "crisis", "answer": "Please call or text 988 now."})
    at = _app(fake)
    assert _form_title(at) == "About you"
    assert any("Fill in your profile" in m.markdown[0].value for m in at.chat_message)
    at.chat_input(key="chat_input").set_value("I don't want to live anymore").run()
    assert not at.exception
    assert fake.turns and fake.turns[0][0] == UID
    assert any("988" in m.markdown[0].value for m in at.chat_message)
    assert _form_title(at) == "About you"               # the form is still there, unchanged
    assert fake.stored == {}                             # nothing saved to the profile


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

def _main(turn_out=None) -> tuple[AppTest, Fake]:
    fake = Fake(stored=_family().model_dump(mode="json"), turn_out=turn_out)
    return _app(fake), fake


def test_dashboard_is_filled_on_login():
    at, _ = _main()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Savings and investments"] == "$163,000"
    assert metrics["Chance your money lasts"] == "59.6%"
    tabs = [t.label for t in at.tabs]
    assert tabs[:2] == ["Chart", "What-if"] and tabs[2].startswith("Things to watch (")
    assert any("Move a slider" in i.value for i in at.info)


def test_chat_runs_a_turn_and_shows_the_masked_question():
    at, fake = _main({"question": "my account is <US_BANK_NUMBER>, net worth?"})
    at.chat_input(key="chat_input").set_value("my account is 12345678901, net worth?").run()
    assert len(fake.turns) == 1                                       # sent once
    assert fake.turns[0][0] == UID and fake.turns[0][2].startswith("my account is 1234")
    texts = [m.value for m in at.markdown]
    assert any("&lt;US_BANK_NUMBER&gt;" in t for t in texts)          # shown, not the number
    assert not any("12345678901" in t for t in texts)
    assert any("Here's what I found." in t for t in texts)


def test_pending_update_needs_confirm():
    proposal = SimpleNamespace(confirmation="Update Sam's annual income from $185,000 to $200,000?")
    at, fake = _main({"pending_update": proposal, "answer": proposal.confirmation})
    at.chat_input(key="chat_input").set_value("Sam makes $200K now").run()
    assert fake.updates == []                                         # nothing saved yet
    at.button(key="confirm_update").click().run()
    assert fake.updates == [(UID, proposal)]


def test_cancel_saves_nothing():
    proposal = SimpleNamespace(confirmation="Update?")
    at, fake = _main({"pending_update": proposal})
    at.chat_input(key="chat_input").set_value("Sam makes $200K now").run()
    at.button(key="cancel_update").click().run()
    assert fake.updates == [] and "pending" not in at.session_state


def test_slider_explains_the_change_and_can_send_it_to_chat():
    at, fake = _main()
    at.slider(key="s-spend").set_value(54).run()
    info = " ".join(i.value for i in at.info)
    assert "54,000" in info and "59.6%" in info and "raises" in info
    metrics = {m.label: m for m in at.metric}
    assert metrics["Chance your money lasts"].value != "59.6%"
    at.button(key="explain_whatif").click().run()
    assert fake.turns[-1][2].startswith("What if we spend $54,000 a year in retirement")


def test_reset_sliders():
    at, _ = _main()
    at.slider(key="s-spend").set_value(54).run()
    at.button(key="reset_sliders").click().run()
    assert at.slider(key="s-spend").value == 60


def test_slider_formats_work_in_every_streamlit_version():
    """No thousands-separator formats: "%,d" breaks the slider in some versions."""
    at, _ = _main()
    for sl in at.slider:
        assert "," not in (sl.proto.format or "")


def test_chat_shows_live_progress_lines():
    at, _ = _main()
    at.chat_input(key="chat_input").set_value("How can I lower my taxes?").run()
    assert not at.exception
