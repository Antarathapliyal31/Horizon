"""Unit tests for step 6: tools/plan_checker.py and tools/tax_strategies.py."""
from __future__ import annotations

import pytest

from models.profile import Account, Contribution, Holdings, Member, SurplusSaved
from tests.test_finance_tools import _family, _k401_household
from tools.plan_checker import plan_checker
from tools.tax_strategies import DISCLAIMER, tax_strategies


def _ids(out):
    return [f["id"] for f in out["findings"]]


# ---------------------------------------------------------------------------
# plan_checker
# ---------------------------------------------------------------------------

def test_unfunded_shortage_is_a_high_finding():
    poor = _family(accounts=[
        Account(name="HYSA", type="cash", owner="Sam", balance=1_000, rate=0.035),
        Account(name="Brokerage", type="non_qualified", owner="Sam", balance=0),
        Account(name="401k", type="qualified", owner="Sam", balance=80_000,
                holdings=Holdings(stocks=80, bonds=20, cash=0)),
    ], surplus_saved=SurplusSaved(pct=0, account="Brokerage"))
    out = plan_checker(poor)
    f = [f for f in out["findings"] if f["id"] == "unfunded_shortage"]
    assert f and f[0]["severity"] == "high" and f[0]["details"]["year"] == 2029
    assert out["ok"] is False


def test_money_running_out_is_a_high_finding():
    out = plan_checker(_family(retirement_spending_goal=400_000))
    assert "money_runs_out" in _ids(out)


def test_emergency_fund_drained_by_down_payment_is_flagged():
    out = plan_checker(_family())
    f = [f for f in out["findings"] if f["id"] == "emergency_fund_after_goal"]
    assert f and f[0]["details"]["year"] == 2029


def test_no_surplus_rule_and_zero_percent_are_both_flagged():
    assert "surplus_not_saved" in _ids(plan_checker(_family(surplus_saved=None)))
    zero = plan_checker(_family(surplus_saved=SurplusSaved(pct=0, account="Brokerage")))
    assert any("Surplus saved before retirement is 0%" in f["message"] for f in zero["findings"])


def test_profile_warnings_are_passed_through():
    out = plan_checker(_family())
    messages = " ".join(f["message"] for f in out["findings"])
    assert "Holdings not classified for: Brokerage" in messages
    assert "only one income" in messages


def test_missing_spending_goal_is_reported_not_crashed():
    out = plan_checker(_family(retirement_spending_goal=None))
    assert "no_spending_goal" in _ids(out)


def test_missing_social_security_estimate_is_low():
    out = plan_checker(_k401_household())
    f = [f for f in out["findings"] if f["id"] == "missing_social_security"]
    assert f and f[0]["severity"] == "low"


def test_findings_sorted_high_first_and_counts_match():
    out = plan_checker(_family(retirement_spending_goal=400_000))
    order = {"high": 0, "medium": 1, "low": 2}
    sev = [order[f["severity"]] for f in out["findings"]]
    assert sev == sorted(sev)
    assert sum(out["counts"].values()) == len(out["findings"])


# ---------------------------------------------------------------------------
# tax_strategies: employer match and room
# ---------------------------------------------------------------------------

def test_missed_employer_match_is_calculated():
    p = _k401_household(contributions=[Contribution(
        account="401k", employee_pct=2, employer_match_pct=100, employer_match_cap_pct=3.5)])
    out = tax_strategies(p)
    m = out["employer_match"][0]
    assert m["getting_full_match"] is False
    assert m["missed_match_per_year"] == pytest.approx(185_000 * 0.015)    # $2,775


def test_full_match_misses_nothing():
    out = tax_strategies(_k401_household())
    assert out["employer_match"][0]["getting_full_match"] is True
    assert out["missed_match_total_per_year"] == 0


def test_401k_room_uses_age_based_limit():
    young = tax_strategies(_k401_household())
    k = [r for r in young["contribution_room"] if r["account"] == "401k"][0]
    assert k["limit"] == 24_500 and k["room_left"] == pytest.approx(24_500 - 12_950)

    older = _k401_household(members=[Member(name="Alex", age=55, annual_income=185_000,
                                            retirement_age=65)])
    k55 = [r for r in tax_strategies(older)["contribution_room"] if r["account"] == "401k"][0]
    assert k55["limit"] == 32_500


def test_spousal_ira_offered_to_non_working_spouse():
    out = tax_strategies(_family())
    riya = [r for r in out["contribution_room"] if r["member"] == "Riya"]
    assert riya and "Spousal IRA" in riya[0]["note"]


# ---------------------------------------------------------------------------
# tax_strategies: Roth IRA eligibility
# ---------------------------------------------------------------------------

def _single(income):
    return _k401_household(members=[Member(name="Alex", age=36, annual_income=income,
                                           retirement_age=60)],
                           contributions=[])


def test_roth_direct_partial_backdoor():
    assert tax_strategies(_single(100_000))["roth_ira"]["status"] == "direct"
    partial = tax_strategies(_single(160_000))["roth_ira"]
    assert partial["status"] == "partial" and 0 < partial["allowed_fraction_of_limit"] < 1
    back = tax_strategies(_single(300_000))["roth_ira"]
    assert back["status"] == "backdoor" and "pro-rata" in back["explanation"]


# ---------------------------------------------------------------------------
# tax_strategies: Roth conversions (12% and 22% shown side by side)
# ---------------------------------------------------------------------------

def test_conversion_window_is_retirement_to_social_security():
    conv = tax_strategies(_family())["roth_conversions"]
    assert conv["available"] is True
    # Sam retires 2050 (age 60) and claims Social Security at 67 in 2057
    assert conv["window"] == {"start_year": 2050, "end_year": 2056, "years": 7}


def test_small_401k_fits_in_the_12_percent_bracket():
    """A married couple's 12% bracket can hold this whole 401(k) over 7 gap years,
    so both options convert the same total; 12% is simply cheaper."""
    s = tax_strategies(_family())["roth_conversions"]["scenarios"]
    s12, s22 = s["fill_12pct"], s["fill_22pct"]
    assert s22["total_converted"] == pytest.approx(s12["total_converted"])
    assert s12["pre_tax_balance_left_after_window"] == pytest.approx(0, abs=1)
    assert s12["average_tax_rate_on_conversions"] <= 0.12 + 1e-9


def test_large_401k_22_percent_converts_more_and_costs_more():
    big = _family(accounts=[
        Account(name="HYSA", type="cash", owner="Sam", balance=65_000, rate=0.035),
        Account(name="Brokerage", type="non_qualified", owner="Sam", balance=18_000),
        Account(name="401k", type="qualified", owner="Sam", balance=1_500_000,
                holdings=Holdings(stocks=80, bonds=20, cash=0)),
    ])
    s = tax_strategies(big)["roth_conversions"]["scenarios"]
    s12, s22 = s["fill_12pct"], s["fill_22pct"]
    assert s22["total_converted"] > s12["total_converted"] > 0
    assert s22["total_federal_tax"] > s12["total_federal_tax"]
    assert s12["pre_tax_balance_left_after_window"] > s22["pre_tax_balance_left_after_window"]
    assert s12["average_tax_rate_on_conversions"] <= 0.12 + 1e-9
    assert s22["average_tax_rate_on_conversions"] <= 0.22 + 1e-9


def test_conversion_explains_paying_tax_from_other_savings():
    conv = tax_strategies(_family())["roth_conversions"]
    assert "other savings" in conv["pay_tax_from"]


def test_no_social_security_estimate_means_no_window():
    conv = tax_strategies(_k401_household())["roth_conversions"]
    assert conv["available"] is False and "Social Security" in conv["reason"]


def test_every_output_ends_with_the_disclaimer():
    for p in (_family(), _k401_household(), _single(300_000)):
        assert tax_strategies(p)["disclaimer"] == DISCLAIMER == \
            "Consult a tax professional for your situation."


def test_comparison_says_12_percent_is_enough_when_it_converts_everything():
    conv = tax_strategies(_family())["roth_conversions"]
    assert "already converts the whole pre-tax balance" in conv["comparison"]
