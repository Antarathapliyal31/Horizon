"""
The demo seed mapping (scripts/demo_seed.py). Uses a small HAND-MADE record shaped
like the dataset, because the real dataset is evaluation-only and not in the repo.
"""
from __future__ import annotations

import json

import pytest

from scripts.demo_seed import (CREDIT_CARD_RATE, band_range, load_records, low_end,
                               map_household, midpoint)
from tools.engine import simulate

FAKE = {
    "members": [
        {"role": "primary", "age": 40, "base_salary": "$100k–$250k",
         "bonus_actual_last_yr": "$1k–$10k", "social_security_projected_age_67": "$1k–$10k"},
        {"role": "spouse", "age": 42, "base_salary": "$50k–$100k",
         "bonus_actual_last_yr": None, "social_security_projected_age_67": "$1k–$10k"},
        {"role": "dependent", "age": 8},
    ],
    "cash_flow": {"savings_rate_pct": 10.0},
    "assets": {
        "checking_accounts": [{"balance": "$10k–$50k"}],
        "savings_accounts": [{"balance": "<$1k"}],
        "brokerage_accounts": [{"balance": "$100k–$250k"}],
        "retirement_accounts": [
            {"account_type": "401k_traditional", "owner": "M-001", "balance": "$100k–$250k"},
            {"account_type": "roth_ira", "owner": "M-002", "balance": "$10k–$50k"},
        ],
        "hsa_accounts": [{"balance": "$10k–$50k"}],
    },
    "liabilities": {
        "mortgage_loans": [{"current_balance": "$250k–$500k", "interest_rate": 0.05,
                            "term_years": 30, "origination_year": 2020,
                            "monthly_payment": "$1k–$10k"}],
        "credit_cards": [{"current_balance": "$1k–$10k"}],
        "student_loans": [], "auto_loans": [],
    },
    "goals": [{"goal_type": "retirement", "target_date": "2051-01-01"},
              {"goal_type": "education_funding", "target_amount": "$100k–$250k",
               "current_progress": "$10k–$50k", "target_date": "2036-09-01"},
              {"goal_type": "home_purchase", "target_amount": "$100k–$250k",
               "current_progress": "$1k–$10k", "target_date": "2030-01-01"}],
    "behavioral_profile": {"risk_tolerance_label": "moderate"},
    "longitudinal": {"methodology": {"baseEquityShare": 0.6}},
}


def test_bands():
    assert band_range("$50k–$100k") == (50_000, 100_000)
    assert band_range("$1M–$3M") == (1_000_000, 3_000_000)
    assert band_range("<$1k") == (0, 1_000)
    assert band_range("negative") is None and midpoint("negative") == 0
    assert midpoint("$50k–$100k") == 75_000 and low_end("$1k–$10k") == 1_000


def test_map_household_builds_a_valid_profile():
    p = map_household(FAKE, ["Ana", "Ben"], 2026)
    ana, ben = p.members
    assert (ana.age, ana.retirement_age, ana.annual_income, ana.bonus) == (40, 65, 175_000, 5_500)
    assert ben.retirement_age == 65                    # same age as the primary, not same year
    assert ana.ss_estimate == 12_000                    # low end of $1k–$10k a month, x12
    assert p.marital_status == "married" and len(p.members) == 2     # dependent skipped
    assert p.risk_tolerance == "balanced"
    names = [a.name for a in p.accounts]
    assert names == ["Cash savings", "Brokerage", "Ana's 401(k)", "Ben's Roth IRA"]
    assert p.accounts[0].balance == 30_500             # checking + savings midpoints
    assert p.accounts[1].holdings.stocks == 60          # exact equity share
    assert [c.account for c in p.contributions] == ["Ana's 401(k)"]


def test_debts_are_derived_consistently():
    p = map_household(FAKE, ["Ana", "Ben"], 2026)
    mortgage, card = p.debts
    assert mortgage.balance == 375_000 and mortgage.rate == 0.05
    assert 2_200 < mortgage.monthly_payment < 2_400    # 24 years left, not the $5.5k midpoint
    assert card.rate == CREDIT_CARD_RATE and card.monthly_payment > 0


def test_house_goal_skipped_when_they_already_have_a_mortgage():
    p = map_household(FAKE, ["Ana", "Ben"], 2026)
    assert [(g.type, g.amount, g.target_year) for g in p.goals] == [("education", 145_000, 2036)]


def test_living_expenses_match_the_dataset_savings_rate():
    p = map_household(FAKE, ["Ana", "Ben"], 2026)
    y = simulate(p, start_year=2026, end_year=2026).years[0]
    assert y["surplus"] == pytest.approx(0.10 * y["gross_income"], abs=100)   # rounding
    assert p.retirement_spending_goal == pytest.approx(0.8 * p.expenses[0].yearly_amount, abs=100)


def test_load_records_reads_jsonl(tmp_path):
    f = tmp_path / "sample.jsonl"
    f.write_text(json.dumps({"archetype_id": "X-01", "household_json": json.dumps(FAKE)}) + "\n")
    assert load_records(f)["X-01"]["cash_flow"]["savings_rate_pct"] == 10.0
