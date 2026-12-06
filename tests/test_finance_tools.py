"""
Unit tests for step 4: engine helpers, balance_sheet, cash_flow, retirement_projection.
Pure Python, no Supabase, no LLM.
"""
from __future__ import annotations

import pytest

from models.profile import (
    Account, Contribution, Expense, Goal, Holdings, HouseholdProfile, Member, SurplusSaved,
)
from tools.balance_sheet import balance_sheet
from tools.cash_flow import cash_flow
from tools.engine import (
    annual_mortgage_payment, federal_tax, settings_from_config, simulate, ss_claim_factor,
    with_overrides,
)
from tools.retirement_projection import retirement_projection
from config.loader import load_assumptions


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------

def _k401_household(**kw) -> HouseholdProfile:
    """The CLAUDE.md check: $80K 401(k), $185K salary, 7% + 3.5% match, age 36 -> 60."""
    data = dict(
        members=[Member(name="Alex", age=36, annual_income=185_000, retirement_age=60)],
        marital_status="single",
        accounts=[Account(name="401k", type="qualified", owner="Alex", balance=80_000,
                          holdings=Holdings(stocks=100, bonds=0, cash=0))],
        contributions=[Contribution(account="401k", employee_pct=7,
                                    employer_match_pct=100, employer_match_cap_pct=3.5)],
        retirement_spending_goal=60_000,
        debts=[],
    )
    data.update(kw)
    return HouseholdProfile(**data)


def _family(**kw) -> HouseholdProfile:
    data = dict(
        members=[
            Member(name="Sam", age=36, annual_income=185_000, bonus=15_000, retirement_age=60,
                   ss_estimate=38_000),
            Member(name="Riya", age=30, annual_income=0, retirement_age=55, ss_estimate=0),
        ],
        marital_status="married",
        accounts=[
            Account(name="HYSA", type="cash", owner="Sam", balance=65_000, rate=0.035),
            Account(name="Brokerage", type="non_qualified", owner="Sam", balance=18_000),
            Account(name="401k", type="qualified", owner="Sam", balance=80_000,
                    holdings=Holdings(stocks=80, bonds=20, cash=0)),
        ],
        contributions=[Contribution(account="401k", employee_pct=7,
                                    employer_match_pct=100, employer_match_cap_pct=3.5)],
        expenses=[
            Expense(name="Rent", yearly_amount=30_600, start_year=2026),
            Expense(name="Car loan", yearly_amount=15_600, start_year=2026, end_year=2029),
            Expense(name="Lifestyle", yearly_amount=13_800, start_year=2026),
        ],
        goals=[Goal(name="House", type="house", target_year=2029, amount=1_000_000,
                    down_payment_pct=20, mortgage_rate=0.065, mortgage_term_years=30)],
        retirement_spending_goal=60_000,
        surplus_saved=SurplusSaved(pct=50, account="Brokerage"),
        risk_tolerance="balanced",
        debts=[],
    )
    data.update(kw)
    return HouseholdProfile(**data)


# ---------------------------------------------------------------------------
# Required check from CLAUDE.md
# ---------------------------------------------------------------------------

def test_required_401k_check_1_617_491():
    """$80K, $185K salary, 10.5% total, 6.33% return, 2.28% raises, 24 years -> $1,617,491."""
    settings = with_overrides(settings_from_config(), stock_return=0.0633, raise_rate=0.0228)
    sim = simulate(_k401_household(), settings, start_year=2027)
    assert sim.retirement_year == 2051
    last_working = [y for y in sim.years if y["phase"] == "working"][-1]
    assert last_working["year"] == 2050
    assert round(last_working["balances"]["401k"]) == 1_617_491


def test_required_check_through_retirement_projection_tool():
    settings = with_overrides(settings_from_config(), stock_return=0.0633, raise_rate=0.0228)
    out = retirement_projection(_k401_household(), start_year=2027, settings=settings)
    assert round(out["balance_at_retirement"]) == 1_617_491
    # today's dollars is smaller than future dollars when inflation > 0
    assert out["balance_at_retirement_today_dollars"] < out["balance_at_retirement"]


def test_years_come_from_ages_not_hardcoded():
    settings = settings_from_config()
    p = _k401_household(members=[Member(name="Alex", age=40, annual_income=185_000,
                                        retirement_age=62)])
    sim = simulate(p, settings, start_year=2026)
    assert sim.retirement_year == 2026 + 22
    assert len([y for y in sim.years if y["phase"] == "working"]) == 22


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def test_federal_tax_single_two_brackets():
    brackets = load_assumptions()["tax_brackets"]["single"]
    # 10% of 12,400 + 12% of (50,000 - 12,400)
    assert federal_tax(50_000, brackets) == pytest.approx(1_240 + 4_512)


def test_federal_tax_zero_and_indexing():
    brackets = load_assumptions()["tax_brackets"]["single"]
    assert federal_tax(0, brackets) == 0
    # Doubling both income and thresholds doubles the tax
    assert federal_tax(100_000, brackets, index=2.0) == pytest.approx(2 * federal_tax(50_000, brackets))


@pytest.mark.parametrize("age,factor", [(62, 0.70), (64, 0.80), (67, 1.00), (70, 1.24)])
def test_ss_claim_factor(age, factor):
    assert ss_claim_factor(age, 67) == pytest.approx(factor)


def test_mortgage_payment_known_value():
    # $400K, 6%, 30 years -> about $2,398.20 a month
    assert annual_mortgage_payment(400_000, 0.06, 30) / 12 == pytest.approx(2398.20, abs=0.01)
    assert annual_mortgage_payment(120_000, 0.0, 10) == pytest.approx(12_000)
    assert annual_mortgage_payment(0, 0.06, 30) == 0


# ---------------------------------------------------------------------------
# balance_sheet
# ---------------------------------------------------------------------------

def test_balance_sheet_groups_and_net_worth():
    out = balance_sheet(_family())
    g = out["groups"]
    assert g["cash"]["total"] == 65_000
    assert g["non_qualified"]["total"] == 18_000
    assert g["qualified"]["total"] == 80_000
    assert g["roth"]["total"] == 0
    assert out["total_assets"] == 163_000
    assert out["net_worth"] == 163_000
    assert sum(x["share_of_assets"] for x in g.values()) == pytest.approx(1.0)


def test_balance_sheet_flags_unknown_holdings_and_untracked_debt():
    out = balance_sheet(_family(debts=None))      # older profile: debts never asked
    brokerage = out["groups"]["non_qualified"]["accounts"][0]
    assert brokerage["holdings_known"] is False
    debts = [a for a in out["assumptions"] if a["name"] == "Debts"][0]
    assert debts["label"] == "optimistic"


# ---------------------------------------------------------------------------
# cash_flow
# ---------------------------------------------------------------------------

def test_rent_stops_in_house_year_and_mortgage_starts():
    out = cash_flow(_family(), start_year=2026)
    by_year = {r["year"]: r for r in out["years"]}
    assert by_year[2029]["mortgage"] > 0
    assert by_year[2028]["mortgage"] == 0
    # Rent is gone from 2030 on (rent rule: ends in the purchase year)
    sim = simulate(_family(), start_year=2026)
    y2030 = [y for y in sim.years if y["year"] == 2030][0]
    index_2030 = sim.years[3]["inflation_index"]          # end of 2029 = index for 2030
    assert y2030["expenses"] == pytest.approx(13_800 * index_2030)   # only lifestyle left


def test_down_payment_shortage_is_covered_by_savings_not_401k():
    out = cash_flow(_family(), start_year=2026)
    r2029 = [r for r in out["years"] if r["year"] == 2029][0]
    assert r2029["surplus"] < 0                            # the down payment year
    assert r2029["shortage_covered_by_savings"] > 0
    sim = simulate(_family(), start_year=2026)
    before = [y for y in sim.years if y["year"] == 2028][0]["balances"]["401k"]
    after = [y for y in sim.years if y["year"] == 2029][0]["balances"]["401k"]
    assert after > before                                  # 401(k) never tapped before retirement


def test_unfunded_shortage_is_flagged():
    poor = _family(accounts=[
        Account(name="HYSA", type="cash", owner="Sam", balance=1_000, rate=0.035),
        Account(name="Brokerage", type="non_qualified", owner="Sam", balance=0),
        Account(name="401k", type="qualified", owner="Sam", balance=80_000,
                holdings=Holdings(stocks=80, bonds=20, cash=0)),
    ], surplus_saved=SurplusSaved(pct=0, account="Brokerage"))
    out = cash_flow(poor, start_year=2026)
    assert out["has_unfunded_shortage"]
    assert 2029 in [s["year"] for s in out["unfunded_shortages"]]


def test_surplus_saved_percentage_is_applied():
    out = cash_flow(_family(), start_year=2026)
    r = out["years"][0]
    assert r["surplus"] > 0
    assert r["surplus_saved"] == pytest.approx(r["surplus"] * 0.5)

    none_saved = cash_flow(_family(surplus_saved=SurplusSaved(pct=0, account="Brokerage")),
                           start_year=2026)
    assert none_saved["years"][0]["surplus_saved"] == 0


def test_employee_contribution_is_capped_at_irs_limit():
    p = _k401_household(contributions=[Contribution(account="401k", employee_pct=50)])
    sim = simulate(p, start_year=2026)
    assert sim.years[0]["employee_contributions"] == pytest.approx(24_500)


# ---------------------------------------------------------------------------
# retirement_projection
# ---------------------------------------------------------------------------

def test_modest_spending_lasts_and_huge_spending_runs_out():
    ok = retirement_projection(_family(retirement_spending_goal=40_000), start_year=2026)
    assert ok["lasts_through_plan_end"] is True
    assert ok["money_runs_out_year"] is None

    bad = retirement_projection(_family(retirement_spending_goal=400_000), start_year=2026)
    assert bad["lasts_through_plan_end"] is False
    assert bad["money_runs_out_year"] >= bad["retirement_year"]
    assert set(bad["money_runs_out_ages"]) == {"Sam", "Riya"}


def test_social_security_reduces_what_comes_from_savings():
    sim = simulate(_family(), start_year=2026)
    # Sam claims at 67 -> 2057
    pre_ss = [y for y in sim.years if y["year"] == 2056][0]
    with_ss = [y for y in sim.years if y["year"] == 2057][0]
    assert pre_ss["ss_income"] == 0
    assert with_ss["ss_income"] > 0
    assert with_ss["need_from_savings"] == pytest.approx(
        with_ss["spending"] + with_ss["mortgage"] + with_ss["goal_outflow"] - with_ss["ss_income"])


def test_withdrawal_order_cash_then_brokerage_then_401k_with_tax_gross_up():
    from tools.engine import WITHDRAWAL_ORDER, _withdraw
    types = {"HYSA": "cash", "Brokerage": "non_qualified", "401k": "qualified", "Roth": "roth"}

    bal = {"HYSA": 10_000, "Brokerage": 10_000, "401k": 10_000, "Roth": 10_000}
    unmet, taken = _withdraw(bal, types, 15_000, WITHDRAWAL_ORDER, 0.15)
    assert unmet == 0
    assert taken == {"HYSA": 10_000, "Brokerage": 5_000}           # 401(k) untouched

    bal = {"HYSA": 10_000, "Brokerage": 10_000, "401k": 10_000, "Roth": 10_000}
    unmet, taken = _withdraw(bal, types, 25_000, WITHDRAWAL_ORDER, 0.15)
    assert taken["401k"] == pytest.approx(5_000 / 0.85)            # grossed up for tax
    assert "Roth" not in taken                                     # Roth last


def test_pre_retirement_shortage_never_uses_401k_or_roth():
    from tools.engine import PRE_RETIREMENT_SOURCES
    assert PRE_RETIREMENT_SOURCES == ("cash", "non_qualified")


def test_requires_spending_goal():
    with pytest.raises(ValueError):
        retirement_projection(_family(retirement_spending_goal=None))


# ---------------------------------------------------------------------------
# Consistency and assumptions
# ---------------------------------------------------------------------------

def test_same_inputs_give_identical_results():
    a = retirement_projection(_family(), start_year=2026)
    b = retirement_projection(_family(), start_year=2026)
    assert a == b


def test_every_assumption_is_labeled():
    for out in (balance_sheet(_family()), cash_flow(_family()), retirement_projection(_family())):
        for item in out["assumptions"]:
            assert item["label"] in ("conservative", "optimistic", "neutral")
            assert item["value"]


def test_unknown_holdings_listed_as_assumption():
    out = retirement_projection(_family())
    names = [a["name"] for a in out["assumptions"]]
    assert "Unknown investments" in names


def test_optimistic_scenario_ends_with_more_money():
    cons = retirement_projection(_family(), settings=settings_from_config("conservative"))
    opt = retirement_projection(_family(), settings=settings_from_config("optimistic"))
    assert opt["balance_at_retirement"] > cons["balance_at_retirement"]
