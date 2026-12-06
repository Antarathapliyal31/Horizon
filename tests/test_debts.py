"""
Debts the household already has (step 14): the model, the tools, the wizard
page, the gap question for older profiles, and chat updates.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from agent.plan import PLAN_SCHEMA, household_brief
from horizon.intake import wizard
from horizon.intake.fields import DEBT_FIELD_IDS, debts_from_answers
from horizon.intake.updates import UpdateRejected, propose_update
from horizon.intake.wizard import GAPS_PAGE_ID
from models.profile import Debt, amortize_year, debt_payoff_year
from tests.test_finance_tools import _family, _k401_household
from tests.test_intake import (ABOUT_SAM, K401, PARTNER, RETIREMENT, SAVINGS, SPENDING, YEAR,
                               _run, _store)
from tools.balance_sheet import balance_sheet
from tools.cash_flow import cash_flow
from tools.engine import simulate
from tools.plan_checker import plan_checker

CAR = Debt(name="Car loan", type="car_loan", balance=20_000, rate=0.07, monthly_payment=500)
CARD = Debt(name="Credit card", type="credit_card", balance=6_500, rate=0.24,
            monthly_payment=250)


def _with_debts(*debts):
    return _k401_household(debts=list(debts))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def test_payment_must_beat_the_interest():
    with pytest.raises(ValidationError, match="more than the monthly interest"):
        Debt(name="Card", type="credit_card", balance=10_000, rate=0.24, monthly_payment=200)
    Debt(name="Card", type="credit_card", balance=10_000, rate=0.24, monthly_payment=201)
    Debt(name="Paid", type="other", balance=0, rate=0.24, monthly_payment=0)   # nothing owed


def test_amortization_and_payoff_year():
    paid, left = amortize_year(20_000, 0.07, 500)
    assert paid == 6_000 and left == pytest.approx(15_249.51, abs=0.01)
    assert debt_payoff_year(CAR, 2026) == 2029
    zero_rate = Debt(name="Family", type="other", balance=1_200, rate=0, monthly_payment=100)
    assert debt_payoff_year(zero_rate, 2026) == 2026          # 12 x $100 this year


def test_debts_none_means_never_asked_and_names_are_unique():
    assert _k401_household(debts=None).debts is None
    assert _k401_household().debts == []
    with pytest.raises(ValidationError, match="Debt names must be unique"):
        _with_debts(CAR, CAR)


def test_payments_count_in_the_expenses_warning():
    p = _k401_household(debts=[Debt(name="Big", type="other", balance=500_000, rate=0.05,
                                    monthly_payment=16_000)])
    assert any(w.startswith("Annual expenses") for w in p.cross_field_warnings(current_year=YEAR))


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def test_balance_sheet_subtracts_debts():
    out = balance_sheet(_with_debts(CAR, CARD), 2026)
    assert out["total_liabilities"] == 26_500
    assert out["net_worth"] == out["total_assets"] - 26_500
    assert [d["paid_off_year"] for d in out["debts"]] == [2029, 2029]
    debts = next(a for a in out["assumptions"] if a["name"] == "Debts")
    assert debts["label"] == "neutral"


def test_no_debts_answer_is_not_flagged_as_optimistic():
    out = balance_sheet(_k401_household(), 2026)
    assert out["total_liabilities"] == 0 and out["debts"] == []
    assert next(a for a in out["assumptions"] if a["name"] == "Debts")["label"] == "neutral"


def test_projection_pays_loans_until_they_are_paid_off():
    without = simulate(_k401_household(), start_year=2026)
    with_car = simulate(_with_debts(CAR), start_year=2026)
    y = {r["year"]: r for r in with_car.years}
    assert y[2026]["debt_payments"] == 6_000                    # fixed, not inflated
    assert y[2027]["debt_payments"] == 6_000
    assert 0 < y[2029]["debt_payments"] < 6_000                 # last, smaller year
    assert y[2030]["debt_payments"] == 0 and y[2030]["debts_remaining"] == 0
    base = {r["year"]: r for r in without.years}
    assert y[2026]["surplus"] == pytest.approx(base[2026]["surplus"] - 6_000)


def test_loan_payments_add_to_the_retirement_need():
    retiree = _k401_household(members=[_k401_household().members[0].model_copy(
        update={"age": 59, "retirement_age": 60})], debts=[CAR])
    rows = [r for r in simulate(retiree, start_year=2026).years if r["phase"] == "retirement"]
    assert rows[0]["debt_payments"] > 0
    assert rows[0]["need_from_savings"] >= rows[0]["spending"] + rows[0]["debt_payments"] - 1


def test_cash_flow_shows_loan_payments():
    rows = cash_flow(_with_debts(CAR), 2026)["years"]
    assert rows[0]["loan_payments"] == 6_000 and rows[0]["debts_remaining"] > 0


def test_high_interest_debt_is_flagged():
    ids = [f["id"] for f in plan_checker(_with_debts(CAR, CARD), 2026)["findings"]]
    assert ids.count("high_interest_debt") == 1                  # the 24% card, not the 7% car
    msg = next(f for f in plan_checker(_with_debts(CARD), 2026)["findings"]
               if f["id"] == "high_interest_debt")["message"]
    assert not any(ch.isdigit() for ch in msg)                  # no numbers for compliance


# ---------------------------------------------------------------------------
# Wizard
# ---------------------------------------------------------------------------

DEBTS_ZERO = {fid: 0 for fid in DEBT_FIELD_IDS}
DEBTS_CAR = {**DEBTS_ZERO, "car_loan_balance": 20_000, "car_loan_payment": 500,
             "car_loan_rate": 7}
YES = {**SPENDING, "has_debts": "yes"}


def _pages(spending, debts=None):
    pages = [("about_you", ABOUT_SAM), ("partner", PARTNER), ("savings", SAVINGS),
             ("k401", K401), ("spending", spending)]
    if debts is not None:
        pages.append(("debts", debts))
    return pages + [("retirement", RETIREMENT)]


def test_no_debts_skips_the_page_and_saves_an_empty_list():
    result, _ = _run(_pages(SPENDING))
    assert result.status == "complete" and result.profile.debts == []


def test_yes_shows_the_debts_page_and_saves_each_debt():
    stored = {}
    for page_id, values in _pages(YES)[:5]:
        result = wizard.submit_page(stored, page_id, values, YEAR)
        stored = _store(result, stored)
    assert result.page.id == "debts"
    groups = {f.group for f in result.page.fields}
    assert groups == {"mortgage", "student_loan", "car_loan", "credit_card"}

    result, _ = _run(_pages(YES, DEBTS_CAR))
    [car] = result.profile.debts
    assert (car.name, car.type, car.balance, car.rate, car.monthly_payment) == \
        ("Car loan", "car_loan", 20_000, 0.07, 500)


def test_debts_page_rejects_a_payment_below_the_interest_and_all_zero():
    stored = {}
    for page_id, values in _pages(YES)[:5]:
        stored = _store(wizard.submit_page(stored, page_id, values, YEAR), stored)
    low = wizard.submit_page(stored, "debts", {**DEBTS_CAR, "car_loan_payment": 100}, YEAR)
    assert low.save is None and "monthly interest" in low.errors["car_loan_payment"]
    empty = wizard.submit_page(stored, "debts", DEBTS_ZERO, YEAR)
    assert "at least one debt" in empty.errors["mortgage_balance"]


def test_switching_to_no_drops_the_debt_answers():
    stored = {}
    for page_id, values in _pages(YES, DEBTS_CAR)[:6]:
        stored = _store(wizard.submit_page(stored, page_id, values, YEAR), stored)
    result = wizard.submit_page(stored, "spending", SPENDING, YEAR)
    answers = result.save.draft.answers
    assert "car_loan_balance" not in answers and result.page.id == "retirement"


def test_old_profile_is_asked_about_debts_once():
    stored = _family(debts=None).model_dump(mode="json")
    first = wizard.next_step(stored, YEAR)
    assert first.page.id == GAPS_PAGE_ID and [f.id for f in first.page.fields] == ["has_debts"]

    no = wizard.submit_page(stored, GAPS_PAGE_ID, {"has_debts": "no"}, YEAR)
    assert no.status == "complete" and no.profile.debts == []
    assert no.save.changes == [{"field": "debts", "old_value": None, "new_value": []}]


def test_old_profile_answering_yes_gets_the_debt_boxes_then_saves():
    stored = _family(debts=None).model_dump(mode="json")
    more = wizard.submit_page(stored, GAPS_PAGE_ID, {"has_debts": "yes"}, YEAR)
    assert more.save is None and len(more.page.fields) == 1 + len(DEBT_FIELD_IDS)

    bad = wizard.submit_page(stored, GAPS_PAGE_ID,
                             {"has_debts": "yes", **DEBTS_CAR, "car_loan_payment": 50}, YEAR)
    assert bad.save is None and "car_loan_payment" in bad.errors

    done = wizard.submit_page(stored, GAPS_PAGE_ID, {"has_debts": "yes", **DEBTS_CAR}, YEAR)
    assert done.status == "complete" and [d.name for d in done.profile.debts] == ["Car loan"]


def test_debts_from_answers():
    assert debts_from_answers({"has_debts": "no"}) == []
    assert [d.type for d in debts_from_answers({"has_debts": "yes", **DEBTS_CAR})] == ["car_loan"]


# ---------------------------------------------------------------------------
# Chat updates
# ---------------------------------------------------------------------------

def test_chat_can_add_a_debt_with_every_number_checked():
    op = {"op": "add_debt", "debt": {"name": "Car loan", "type": "car_loan", "balance": 20000,
                                     "rate": 0.07, "monthly_payment": 450}}
    msg = "I took out a car loan: $20,000 at 7%, paying $450 a month"
    p = propose_update(_k401_household(), op, msg, YEAR)
    assert p.new_profile.debts[0].rate == 0.07
    assert "Car loan balance" in p.confirmation and "7%" in p.confirmation
    with pytest.raises(UpdateRejected, match="couldn't find"):
        propose_update(_k401_household(), op, "I took out a car loan of $20,000", YEAR)


def test_chat_add_debt_works_when_debts_were_never_asked():
    op = {"op": "add_debt", "debt": {"name": "Card", "type": "credit_card", "balance": 3000,
                                     "rate": 0.2, "monthly_payment": 150}}
    p = propose_update(_k401_household(debts=None), op,
                       "I have a credit card balance of $3,000 at 20%, paying $150 a month", YEAR)
    assert [d.name for d in p.new_profile.debts] == ["Card"]


def test_chat_can_set_a_debt_balance_and_rate():
    p = propose_update(_with_debts(CAR), {"op": "set", "path": "debts.Car loan.balance",
                                          "value": 15000},
                       "my car loan is down to $15,000", YEAR)
    assert p.confirmation == "Update Car loan balance from $20,000 to $15,000?"
    r = propose_update(_with_debts(CAR), {"op": "set", "path": "debts.Car loan.rate",
                                          "value": 0.05}, "I refinanced to 5%", YEAR)
    assert r.new_profile.debts[0].rate == 0.05
    with pytest.raises(UpdateRejected):
        propose_update(_with_debts(CAR), {"op": "set", "path": "debts.Car loan.rate",
                                          "value": 0.05}, "I refinanced my car loan", YEAR)


def test_chat_can_remove_a_paid_off_debt():
    p = propose_update(_with_debts(CAR, CARD), {"op": "remove_debt", "name": "Credit card"},
                       "I paid off my credit card", YEAR)
    assert p.confirmation == "Remove 'Credit card' from your debts (paid off)?"
    assert [d.name for d in p.new_profile.debts] == ["Car loan"]
    with pytest.raises(UpdateRejected, match="couldn't find a debt"):
        propose_update(_with_debts(CAR), {"op": "remove_debt", "name": "Boat"}, "paid off", YEAR)


def test_payment_too_low_from_chat_is_rejected():
    op = {"op": "add_debt", "debt": {"name": "Card", "type": "credit_card", "balance": 10000,
                                     "rate": 0.24, "monthly_payment": 100}}
    with pytest.raises(UpdateRejected, match="isn't valid"):
        propose_update(_k401_household(), op, "card: $10,000 at 24%, paying $100 a month", YEAR)


def test_plan_step_knows_about_debts():
    item = PLAN_SCHEMA["properties"]["proposed_update"]["items"]
    assert {"add_debt", "remove_debt"} <= set(item["properties"]["op"]["enum"])
    assert household_brief(_with_debts(CAR))["debts"] == [{"name": "Car loan", "type": "car_loan"}]
    assert household_brief(_k401_household(debts=None))["debts"] is None


# ---------------------------------------------------------------------------
# Social Security in the wizard (optional) and "Your profile"
# ---------------------------------------------------------------------------

def test_social_security_is_optional_and_saved_per_year():
    blank, _ = _run(_pages(SPENDING))
    assert all(m.ss_estimate is None for m in blank.profile.members)
    with_ss, _ = _run([("about_you", {**ABOUT_SAM, "m0_ss_monthly": 2500}),
                       ("partner", {**PARTNER, "m1_ss_monthly": ""})] + _pages(SPENDING)[2:])
    sam, riya = with_ss.profile.members
    assert sam.ss_estimate == 30_000 and riya.ss_estimate is None


def test_social_security_box_rejects_negative_amounts():
    r = wizard.submit_page({}, "about_you", {**ABOUT_SAM, "m0_ss_monthly": -5}, YEAR)
    assert r.save is None and "m0_ss_monthly" in r.errors


def test_profile_tables_show_what_horizon_knows():
    from horizon.ui.logic import profile_tables
    t = profile_tables(_with_debts(CAR), 2026)
    assert list(t) == ["People", "Accounts", "401(k) contributions", "Debts", "Retirement plan"]
    assert t["Debts"][0]["Paid off in"] == 2029 and t["Debts"][0]["Rate"] == "7%"
    assert t["People"][0]["Social Security (yearly, at 67)"] == "Not entered"
    assert profile_tables(_k401_household(debts=None), 2026)["Retirement plan"][0]["Debts"] \
        == "Not asked yet"


def test_roth_conversions_also_come_in_todays_dollars():
    from tools.tax_strategies import tax_strategies
    rc = tax_strategies(_family(), 2026)["roth_conversions"]
    assert rc["available"]
    s = rc["scenarios"]["fill_12pct"]
    assert 0 < s["total_converted_today_dollars"] < s["total_converted"]
    assert 0 < s["total_federal_tax_today_dollars"] < s["total_federal_tax"]


def test_writer_must_label_future_dollars():
    from agent.compose import COMPOSE_SYSTEM
    assert 'in <year> dollars' in COMPOSE_SYSTEM and "today_dollars fields" in COMPOSE_SYSTEM


def test_drafts_saved_before_the_social_security_box_dont_go_back():
    about = {"m0_name": "Taylor", "m0_age": 40, "m0_income": 120000.0,
             "m0_retirement_age": 65, "marital_status": "single"}
    assert wizard.next_step({"draft": {"answers": about}}, YEAR).page.id == "savings"


# ---------------------------------------------------------------------------
# Goals page in the wizard, and the answer format
# ---------------------------------------------------------------------------

GOALS_ZERO = {"house_amount": 0, "college_amount": 0, "car_amount": 0}
HOUSE = {**GOALS_ZERO, "house_amount": 600_000, "house_year": 2030, "house_down_pct": 20,
         "house_rate": 6.5, "house_term": 30}
WANTS_GOALS = {**SPENDING, "has_goals": "yes"}


def _goal_pages(goals):
    return [("about_you", ABOUT_SAM), ("partner", PARTNER), ("savings", SAVINGS),
            ("k401", K401), ("spending", WANTS_GOALS), ("goals", goals),
            ("retirement", RETIREMENT)]


def test_goals_page_appears_with_house_loan_defaults_filled_in():
    stored = {}
    for page_id, values in _goal_pages(HOUSE)[:5]:
        r = wizard.submit_page(stored, page_id, values, YEAR)
        stored = _store(r, stored)
    assert r.page.id == "goals"
    shown = {f.id: f.value for f in r.page.fields}
    assert (shown["house_down_pct"], shown["house_rate"], shown["house_term"]) == (20, 6.5, 30)
    assert shown["house_year"] is None and shown["house_amount"] is None


def test_house_goal_is_saved_with_its_mortgage_and_ends_rent():
    result, _ = _run(_goal_pages(HOUSE))
    [house] = result.profile.goals
    assert (house.type, house.target_year, house.amount, house.mortgage_rate,
            house.mortgage_term_years, house.down_payment_pct) == \
        ("house", 2030, 600_000, 0.065, 30, 20)
    rent = next(e for e in result.profile.expenses if e.name == "Rent")
    assert rent.end_year == 2030                     # the existing house rule


def test_college_and_car_goals():
    result, _ = _run(_goal_pages({**GOALS_ZERO, "college_amount": 120_000, "college_year": 2036,
                                  "car_amount": 35_000, "car_year": 2028}))
    assert [(g.name, g.type, g.target_year) for g in result.profile.goals] == \
        [("College", "education", 2036), ("Car", "car", 2028)]


def test_goal_rules():
    stored = {}
    for page_id, values in _goal_pages(HOUSE)[:5]:
        stored = _store(wizard.submit_page(stored, page_id, values, YEAR), stored)
    no_year = wizard.submit_page(stored, "goals", {**HOUSE, "house_year": None}, YEAR)
    assert no_year.save is None and "house_year" in no_year.errors
    nothing = wizard.submit_page(stored, "goals", GOALS_ZERO, YEAR)
    assert "at least one goal" in nothing.errors["house_amount"]
    no_rate = wizard.submit_page(stored, "goals", {**HOUSE, "house_rate": None}, YEAR)
    assert "house_rate" in no_rate.errors


def test_no_goals_means_none_saved():
    result, _ = _run(_pages(SPENDING))
    assert result.profile.goals == []


def test_assumptions_come_last_and_fold_in_chat():
    from agent.compose import DISCLAIMER, assemble
    from horizon.ui.logic import split_assumptions
    answer = assemble({"direct_answer": "About 60%.", "what_it_means": "Means x.",
                       "what_you_can_change": "Spend less.", "warnings": "Watch y."},
                      [{"name": "Stock return", "value": "7% a year", "label": "conservative"}],
                      ["monte_carlo"])
    assert answer.index("**Things to watch**") < answer.index("**Assumptions**") \
        < answer.index(DISCLAIMER)
    before, assumptions, after = split_assumptions(answer)
    assert "Watch y." in before and "**Assumptions**" not in before
    assert assumptions.startswith("- Stock return") and DISCLAIMER in after
    old = "A\n\n**Assumptions**\n- x\n\n**What you can change**\nB\n\n_disc_"   # older order
    assert split_assumptions(old) == ("A", "- x", "**What you can change**\nB\n\n_disc_")
    assert split_assumptions("Hi there") == ("Hi there", "", "")


# ---------------------------------------------------------------------------
# Home value (the home they own today)
# ---------------------------------------------------------------------------

def test_home_value_counts_in_net_worth_but_not_in_savings():
    out = balance_sheet(_k401_household(home_value=400_000, debts=[CAR]), 2026)
    assert out["total_assets"] == 80_000 and out["home_value"] == 400_000
    assert out["net_worth"] == 80_000 + 400_000 - 20_000
    assert next(a for a in out["assumptions"] if a["name"] == "Home value")["label"] == "neutral"


def test_home_value_is_never_spent_in_the_plan():
    a = simulate(_k401_household(), start_year=2026)
    b = simulate(_k401_household(home_value=900_000), start_year=2026)
    assert [y["total_balance"] for y in a.years] == [y["total_balance"] for y in b.years]


def test_home_value_from_the_wizard_and_chat():
    result, _ = _run([("about_you", ABOUT_SAM), ("partner", PARTNER), ("savings", SAVINGS),
                      ("k401", K401), ("spending", {**SPENDING, "rent_monthly": 0,
                                                    "home_value": 650_000}),
                      ("retirement", RETIREMENT)])
    assert result.profile.home_value == 650_000
    p = propose_update(result.profile, {"op": "set", "path": "home_value", "value": 700000},
                       "our house is worth about $700K now", YEAR)
    assert p.confirmation == "Update home value from $650,000 to $700,000?"


def test_net_worth_line():
    from horizon.ui.logic import net_worth_line
    assert net_worth_line({"home_value": 375_000, "total_liabilities": 240_500,
                           "net_worth": 216_500}) == \
        "Home: $375,000 · Debts: $240,500 · Net worth: $216,500 (car values not included)"
    assert "home value not entered" in net_worth_line(
        {"home_value": 0, "total_liabilities": 1_000, "net_worth": 5_000})


def test_plan_pdf_is_built_from_the_dashboard_numbers():
    from horizon.ui.logic import baseline
    from horizon.ui.report import build_plan_pdf
    profile = _family(debts=[CAR], home_value=500_000)
    pdf = build_plan_pdf(profile, baseline(profile, 2026), 2026)
    assert pdf.startswith(b"%PDF") and len(pdf) > 20_000
