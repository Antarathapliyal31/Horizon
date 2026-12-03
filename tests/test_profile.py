"""
Validation tests for models/profile.py.
One section per model; fix-specific tests are labelled with their fix number.
"""

from __future__ import annotations

from datetime import datetime, timezone, timedelta

import pytest
from pydantic import ValidationError

from config.loader import k401_limits as _load_k401_limits
from models.profile import (
    _effective_k401_limit,
    Account,
    Contribution,
    Expense,
    Goal,
    Holdings,
    HouseholdProfile,
    Member,
    SurplusSaved,
)

# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------

def _member(**kw) -> Member:
    defaults = dict(name="Alice", age=35, annual_income=185_000, retirement_age=65)
    defaults.update(kw)
    return Member(**defaults)


def _account(**kw) -> Account:
    defaults = dict(name="Savings", type="cash", owner="Alice", balance=10_000, rate=0.045)
    defaults.update(kw)
    return Account(**defaults)


def _k401(owner="Alice", **kw) -> Account:
    defaults = dict(name="401k", type="qualified", owner=owner, balance=80_000,
                    holdings=Holdings(stocks=80, bonds=15, cash=5))
    defaults.update(kw)
    return Account(**defaults)


def _profile(**kw) -> HouseholdProfile:
    defaults = dict(members=[_member()], marital_status="single")
    defaults.update(kw)
    return HouseholdProfile(**defaults)


# ---------------------------------------------------------------------------
# Holdings
# ---------------------------------------------------------------------------

def test_holdings_valid():
    h = Holdings(stocks=60, bonds=30, cash=10)
    assert h.stocks == 60


def test_holdings_must_sum_to_100():
    with pytest.raises(ValidationError, match="sum to 100"):
        Holdings(stocks=60, bonds=30, cash=5)


def test_holdings_negative_component():
    with pytest.raises(ValidationError):
        Holdings(stocks=-1, bonds=60, cash=41)


# ---------------------------------------------------------------------------
# Member
# ---------------------------------------------------------------------------

def test_member_valid():
    m = _member()
    assert m.plan_end_age == 95


def test_member_age_too_young():
    with pytest.raises(ValidationError):
        _member(age=17)


def test_member_age_too_old():
    with pytest.raises(ValidationError):
        _member(age=101, retirement_age=80)


def test_member_retirement_not_after_age():
    with pytest.raises(ValidationError, match="later than age"):
        _member(age=40, retirement_age=40)


def test_member_retirement_exceeds_max():
    with pytest.raises(ValidationError):
        _member(retirement_age=81)


def test_member_ss_claim_age_out_of_range():
    with pytest.raises(ValidationError):
        _member(ss_claim_age=61)


def test_member_negative_income():
    with pytest.raises(ValidationError):
        _member(annual_income=-1)


# fix 7 — plan_end_age > retirement_age
def test_member_plan_end_age_must_exceed_retirement_age():
    with pytest.raises(ValidationError, match="plan_end_age"):
        _member(age=35, retirement_age=65, plan_end_age=65)


def test_member_plan_end_age_equal_retirement_age_rejected():
    with pytest.raises(ValidationError, match="plan_end_age"):
        _member(age=35, retirement_age=65, plan_end_age=64)


def test_member_plan_end_age_max_110():
    with pytest.raises(ValidationError):
        _member(plan_end_age=111)


def test_member_plan_end_age_valid():
    m = _member(age=35, retirement_age=65, plan_end_age=100)
    assert m.plan_end_age == 100


# ---------------------------------------------------------------------------
# Account
# ---------------------------------------------------------------------------

def test_account_cash_requires_rate():
    with pytest.raises(ValidationError, match="require a rate"):
        Account(name="Savings", type="cash", owner="Alice", balance=10_000)


def test_account_cash_rate_too_high():
    with pytest.raises(ValidationError):
        Account(name="Savings", type="cash", owner="Alice", balance=10_000, rate=0.21)


def test_account_cash_valid():
    a = _account(rate=0.045)
    assert a.rate == 0.045


def test_account_non_cash_no_rate_ok():
    a = _k401()
    assert a.rate is None


def test_account_negative_balance():
    with pytest.raises(ValidationError):
        _account(balance=-1)


# ---------------------------------------------------------------------------
# Contribution
# ---------------------------------------------------------------------------

def test_contribution_valid():
    c = Contribution(account="401k", employee_pct=7, employer_match_pct=50,
                     employer_match_cap_pct=7)
    assert c.employee_pct == 7


def test_contribution_pct_over_100():
    with pytest.raises(ValidationError):
        Contribution(account="401k", employee_pct=101)


def test_contribution_pct_negative():
    with pytest.raises(ValidationError):
        Contribution(account="401k", employee_pct=-1)


# ---------------------------------------------------------------------------
# Expense
# ---------------------------------------------------------------------------

def test_expense_valid():
    e = Expense(name="Rent", yearly_amount=18_000, start_year=2024, end_year=2027)
    assert e.end_year == 2027


def test_expense_end_before_start():
    with pytest.raises(ValidationError, match="end_year"):
        Expense(name="Rent", yearly_amount=18_000, start_year=2027, end_year=2026)


def test_expense_no_end_year():
    e = Expense(name="Groceries", yearly_amount=12_000, start_year=2024)
    assert e.end_year is None


# fix 7 — year range
def test_expense_start_year_too_early():
    with pytest.raises(ValidationError):
        Expense(name="Old", yearly_amount=1_000, start_year=1899)


def test_expense_end_year_too_late():
    with pytest.raises(ValidationError):
        Expense(name="Future", yearly_amount=1_000, start_year=2024, end_year=2151)


# ---------------------------------------------------------------------------
# Goal
# ---------------------------------------------------------------------------

# fix 5 — mortgage_rate cap
def test_goal_mortgage_rate_too_high():
    with pytest.raises(ValidationError):
        Goal(name="House", type="house", target_year=2027, amount=400_000,
             mortgage_rate=0.21)


def test_goal_mortgage_rate_at_cap_valid():
    g = Goal(name="House", type="house", target_year=2027, amount=400_000,
             mortgage_rate=0.20)
    assert g.mortgage_rate == 0.20


def test_goal_negative_amount():
    with pytest.raises(ValidationError):
        Goal(name="Car", type="car", target_year=2026, amount=-1_000)


# fix 6 — Goal.type required
def test_goal_type_required():
    with pytest.raises(ValidationError):
        Goal(name="House", target_year=2027, amount=400_000)  # type missing


def test_goal_type_invalid():
    with pytest.raises(ValidationError):
        Goal(name="Boat", type="boat", target_year=2027, amount=50_000)


# fix 7 — year range
def test_goal_target_year_too_early():
    with pytest.raises(ValidationError):
        Goal(name="House", type="house", target_year=1899, amount=400_000)


def test_goal_target_year_too_late():
    with pytest.raises(ValidationError):
        Goal(name="House", type="house", target_year=2151, amount=400_000)


# ---------------------------------------------------------------------------
# HouseholdProfile — structural validators
# ---------------------------------------------------------------------------

def test_profile_valid_minimal():
    p = _profile()
    assert len(p.members) == 1


def test_profile_requires_at_least_one_member():
    with pytest.raises(ValidationError):
        HouseholdProfile(members=[], marital_status="single")


def test_profile_max_two_members():
    with pytest.raises(ValidationError):
        HouseholdProfile(
            members=[_member(name="A"), _member(name="B"), _member(name="C")],
            marital_status="married",
        )


# fix 7 — single => exactly 1 member
def test_single_requires_exactly_one_member():
    with pytest.raises(ValidationError, match="exactly 1 member"):
        HouseholdProfile(
            members=[_member(name="Alice"), _member(name="Bob")],
            marital_status="single",
        )


# fix 4 — unique member names
def test_duplicate_member_names_rejected():
    with pytest.raises(ValidationError, match="unique"):
        HouseholdProfile(
            members=[_member(name="Alice"), _member(name="Alice")],
            marital_status="married",
        )


# fix 4 — unique account names
def test_duplicate_account_names_rejected():
    with pytest.raises(ValidationError, match="unique"):
        _profile(
            accounts=[_account(name="Savings"), _account(name="Savings")],
        )


# fix 4 — account.owner must be a known member
def test_account_owner_unknown_member_rejected():
    with pytest.raises(ValidationError, match="not a member name"):
        _profile(accounts=[_account(owner="Bob")])


# fix 4 — contribution.account must be a known account
def test_contribution_unknown_account_rejected():
    with pytest.raises(ValidationError, match="unknown account"):
        _profile(
            accounts=[_account()],
            contributions=[Contribution(account="NonExistent", employee_pct=5)],
        )


# fix 4 — surplus_saved.account must be a known account
def test_surplus_saved_unknown_account_rejected():
    with pytest.raises(ValidationError, match="unknown account"):
        _profile(surplus_saved=SurplusSaved(pct=20, account="Ghost"))


# ---------------------------------------------------------------------------
# House-purchase rent rule
# ---------------------------------------------------------------------------

def test_house_goal_caps_rent_with_no_end_year():
    p = _profile(
        accounts=[_account()],
        expenses=[Expense(name="Rent", yearly_amount=18_000, start_year=2024)],
        goals=[Goal(name="Primary Home", type="house", target_year=2027, amount=400_000)],
    )
    rent = next(e for e in p.expenses if e.name == "Rent")
    assert rent.end_year == 2027


def test_house_goal_caps_rent_ending_after_purchase():
    p = _profile(
        accounts=[_account()],
        expenses=[Expense(name="Rent", yearly_amount=18_000, start_year=2024, end_year=2030)],
        goals=[Goal(name="Primary Home", type="house", target_year=2027, amount=400_000)],
    )
    rent = next(e for e in p.expenses if e.name == "Rent")
    assert rent.end_year == 2027


def test_house_goal_does_not_extend_rent_ending_before_purchase():
    p = _profile(
        accounts=[_account()],
        expenses=[Expense(name="Rent", yearly_amount=18_000, start_year=2024, end_year=2026)],
        goals=[Goal(name="Primary Home", type="house", target_year=2027, amount=400_000)],
    )
    rent = next(e for e in p.expenses if e.name == "Rent")
    assert rent.end_year == 2026


# fix 6 — rent rule is triggered by goal.type == "house", not name
def test_rent_rule_uses_type_not_name():
    """A goal named 'house' but typed 'other' must NOT cap rent."""
    p = _profile(
        accounts=[_account()],
        expenses=[Expense(name="Rent", yearly_amount=18_000, start_year=2024)],
        goals=[Goal(name="house", type="other", target_year=2027, amount=400_000)],
    )
    rent = next(e for e in p.expenses if e.name == "Rent")
    assert rent.end_year is None


def test_rent_rule_requires_house_type_regardless_of_name():
    """A goal typed 'house' with an arbitrary name DOES cap rent."""
    p = _profile(
        accounts=[_account()],
        expenses=[Expense(name="Rent", yearly_amount=18_000, start_year=2024)],
        goals=[Goal(name="Dream Home", type="house", target_year=2029, amount=500_000)],
    )
    rent = next(e for e in p.expenses if e.name == "Rent")
    assert rent.end_year == 2029


# ---------------------------------------------------------------------------
# cross_field_warnings
# ---------------------------------------------------------------------------

def _investing_profile(stocks_pct: float, risk: str, unclassified_balance: float = 0) -> HouseholdProfile:
    """Helper: one classified account with given stock %, optional unclassified account."""
    accounts: list[Account] = [
        _account(name="Savings"),
        _k401(name="401k", owner="Alice",
               holdings=Holdings(stocks=stocks_pct, bonds=100 - stocks_pct, cash=0)),
    ]
    if unclassified_balance > 0:
        accounts.append(Account(name="Brokerage", type="non_qualified", owner="Alice",
                                balance=unclassified_balance))
    return HouseholdProfile(
        members=[_member()],
        marital_status="single",
        accounts=accounts,
        risk_tolerance=risk,
    )


# fix 1 — weighted stocks over classified balances only
def test_risk_tolerance_denominator_is_classified_balance_only():
    """
    Classified account: $10k at 100% stocks.
    Unclassified account: $100k (no holdings).
    Old bug: 10k*100 / 110k = 9% → no warning for 'conservative'.
    Fix:     10k*100 / 10k  = 100% → warning for 'conservative'.
    """
    p = _investing_profile(stocks_pct=100, risk="conservative", unclassified_balance=100_000)
    # Override 401k balance to 10k to make numbers clear
    p.accounts[1].balance = 10_000
    warnings = p.cross_field_warnings()
    assert any("Risk tolerance" in w for w in warnings), warnings


def test_risk_tolerance_no_warning_when_aligned():
    p = _investing_profile(stocks_pct=30, risk="conservative")
    warnings = p.cross_field_warnings()
    assert not any("Risk tolerance" in w for w in warnings)


def test_risk_tolerance_skipped_when_no_classified_accounts():
    """No warning when ALL investment accounts are unclassified."""
    p = HouseholdProfile(
        members=[_member()],
        marital_status="single",
        accounts=[
            _account(name="Savings"),
            Account(name="401k", type="qualified", owner="Alice", balance=80_000),
        ],
        risk_tolerance="aggressive",
    )
    warnings = p.cross_field_warnings()
    assert not any("Risk tolerance" in w for w in warnings)


# fix 2 — only active expenses count
def test_expenses_vs_income_ignores_expired_expenses(monkeypatch):
    """Expense that ended last year must not inflate the active total."""
    p = HouseholdProfile(
        members=[_member(annual_income=50_000)],
        marital_status="single",
        expenses=[
            Expense(name="Old rent", yearly_amount=100_000, start_year=2020, end_year=2025),
            Expense(name="Groceries", yearly_amount=12_000, start_year=2024),
        ],
    )
    # current_year=2026: old rent ended 2025, only groceries ($12k) is active
    warnings = p.cross_field_warnings(current_year=2026)
    assert not any("exceed income" in w for w in warnings)


def test_expenses_vs_income_ignores_future_expenses():
    """Expense that hasn't started yet must not count."""
    p = HouseholdProfile(
        members=[_member(annual_income=50_000)],
        marital_status="single",
        expenses=[
            Expense(name="Future mortgage", yearly_amount=100_000, start_year=2030),
            Expense(name="Groceries", yearly_amount=12_000, start_year=2024),
        ],
    )
    warnings = p.cross_field_warnings(current_year=2026)
    assert not any("exceed income" in w for w in warnings)


def test_expenses_vs_income_counts_currently_active_expense():
    p = HouseholdProfile(
        members=[_member(annual_income=10_000)],
        marital_status="single",
        expenses=[Expense(name="Living", yearly_amount=60_000, start_year=2024)],
    )
    warnings = p.cross_field_warnings(current_year=2026)
    assert any("exceed income" in w for w in warnings)


def test_emergency_fund_ignores_inactive_expenses():
    """With inactive expenses excluded, $5k cash should be enough for $1k/yr active."""
    p = HouseholdProfile(
        members=[_member()],
        marital_status="single",
        accounts=[_account(name="Savings", balance=5_000)],
        expenses=[
            Expense(name="Past", yearly_amount=100_000, start_year=2020, end_year=2025),
            Expense(name="Current", yearly_amount=1_200, start_year=2024),  # $100/mo
        ],
    )
    # 3 months of $1200/yr = $300. Cash is $5000 → no warning.
    warnings = p.cross_field_warnings(current_year=2026)
    assert not any("Emergency fund" in w for w in warnings)


# fix 3 — age-based 401(k) limits
def test_k401_limit_under_50():
    assert _effective_k401_limit(35, _load_k401_limits()) == 24_500


def test_k401_limit_age_50():
    assert _effective_k401_limit(50, _load_k401_limits()) == 24_500 + 8_000


def test_k401_limit_age_59():
    assert _effective_k401_limit(59, _load_k401_limits()) == 24_500 + 8_000


def test_k401_limit_age_60():
    assert _effective_k401_limit(60, _load_k401_limits()) == 24_500 + 11_250


def test_k401_limit_age_63():
    assert _effective_k401_limit(63, _load_k401_limits()) == 24_500 + 11_250


def test_k401_limit_age_64():
    assert _effective_k401_limit(64, _load_k401_limits()) == 24_500 + 8_000


def test_k401_warning_uses_age_based_limit_no_warning_for_catchup_eligible():
    """
    Member age 55 contributes $25k/yr (above base $24.5k but below catch-up $32.5k).
    Should NOT warn.
    """
    # salary $500k, employee_pct=5% → $25k. Over base, under catch-up.
    p = HouseholdProfile(
        members=[_member(age=55, annual_income=500_000, retirement_age=65)],
        marital_status="single",
        accounts=[_account(name="Savings"), _k401(name="401k")],
        contributions=[Contribution(account="401k", employee_pct=5)],
    )
    warnings = p.cross_field_warnings()
    assert not any("401(k)" in w for w in warnings)


def test_k401_warning_fires_for_under_50_exceeding_base():
    """Member age 35 contributes $25k/yr — over the $24.5k base limit."""
    p = HouseholdProfile(
        members=[_member(age=35, annual_income=500_000, retirement_age=65)],
        marital_status="single",
        accounts=[_account(name="Savings"), _k401(name="401k")],
        contributions=[Contribution(account="401k", employee_pct=5)],
    )
    warnings = p.cross_field_warnings()
    assert any("401(k)" in w for w in warnings)


def test_k401_warning_fires_for_60_63_exceeding_super_catchup():
    """Member age 62 contributes $37k/yr — over the $35.75k super catch-up limit."""
    p = HouseholdProfile(
        members=[_member(age=62, annual_income=740_000, retirement_age=70)],
        marital_status="single",
        accounts=[_account(name="Savings"), _k401(name="401k", owner="Alice")],
        contributions=[Contribution(account="401k", employee_pct=5)],  # 5% * 740k = 37k
    )
    warnings = p.cross_field_warnings()
    assert any("401(k)" in w for w in warnings)
