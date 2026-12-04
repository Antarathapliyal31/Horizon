"""Unit tests for step 5: tools/monte_carlo.py (pure Python, no Supabase, no LLM)."""
from __future__ import annotations

import copy
import time

import numpy as np
import pytest

import tools.monte_carlo as mc_module
from config.loader import load_assumptions
from tests.test_finance_tools import _family
from tools.monte_carlo import monte_carlo
from tools.retirement_projection import retirement_projection


def _config_with(**mc_changes):
    cfg = copy.deepcopy(load_assumptions())
    for key, value in mc_changes.items():
        if key == "volatility":
            cfg["monte_carlo"]["volatility"].update(value)
        else:
            cfg["monte_carlo"][key] = value
    return lambda: cfg


# ---------------------------------------------------------------------------
# Consistency (agenda item 3: same question -> same numbers)
# ---------------------------------------------------------------------------

def test_same_inputs_same_seed_identical_results():
    a = monte_carlo(_family(), trials=200)
    b = monte_carlo(_family(), trials=200)
    assert a == b


def test_different_seed_changes_the_draws():
    a = monte_carlo(_family(), trials=200, seed=1)
    b = monte_carlo(_family(), trials=200, seed=2)
    assert a["fan_chart"]["today_dollars"]["50"] != b["fan_chart"]["today_dollars"]["50"]


def test_seed_comes_from_config_by_default():
    out = monte_carlo(_family(), trials=50)
    assert out["seed"] == load_assumptions()["monte_carlo"]["seed"]


def test_zero_volatility_matches_the_fixed_rate_projection(monkeypatch):
    """With no randomness, every trial is the deterministic path: proves both
    tools really share one engine."""
    monkeypatch.setattr(mc_module, "load_assumptions", _config_with(
        volatility={"stocks_stdev": 0.0, "bonds_stdev": 0.0, "inflation_stdev": 0.0}))
    mc = monte_carlo(_family(), trials=20)
    det = retirement_projection(_family())
    det_today = [y["total_today"] for y in det["yearly_balances"]]
    assert mc["fan_chart"]["today_dollars"]["50"] == pytest.approx(det_today)
    assert mc["fan_chart"]["today_dollars"]["10"] == pytest.approx(det_today)
    assert mc["success_rate"] == (1.0 if det["lasts_through_plan_end"] else 0.0)


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

def test_buckets_add_up_to_all_trials():
    out = monte_carlo(_family(retirement_spending_goal=110_000), trials=300)
    b = out["coverage_buckets"]
    assert b["90_100"]["trials"] + b["65_89"]["trials"] + b["under_65"]["trials"] == 300
    assert out["fully_covered_trials"] <= b["90_100"]["trials"]
    assert 0.0 <= out["success_rate"] <= 1.0


def test_fan_chart_has_five_ordered_lines_for_every_year():
    out = monte_carlo(_family(), trials=200)
    fan = out["fan_chart"]
    assert fan["percentiles"] == [10, 30, 50, 70, 90]
    n = len(fan["years"])
    lines = [fan["today_dollars"][str(p)] for p in fan["percentiles"]]
    assert all(len(line) == n for line in lines)
    for year_idx in range(n):
        values = [line[year_idx] for line in lines]
        assert values == sorted(values)          # 10th <= 30th <= ... <= 90th


def test_spending_less_never_lowers_the_success_rate():
    high = monte_carlo(_family(retirement_spending_goal=120_000), trials=300)
    low = monte_carlo(_family(retirement_spending_goal=60_000), trials=300)
    assert low["success_rate"] >= high["success_rate"]


def test_failed_trials_run_out_after_retirement():
    out = monte_carlo(_family(retirement_spending_goal=150_000), trials=300)
    assert out["success_rate"] < 1.0
    ages = out["median_runout_ages_in_failed_trials"]
    assert ages["Sam"] >= 60                      # Sam retires at 60


def test_no_failures_means_no_runout_age():
    out = monte_carlo(_family(retirement_spending_goal=10_000), trials=100)
    assert out["success_rate"] == 1.0
    assert out["median_runout_ages_in_failed_trials"] is None


def test_requires_spending_goal():
    with pytest.raises(ValueError):
        monte_carlo(_family(retirement_spending_goal=None))


def test_assumptions_are_labeled_and_mention_simplifications():
    out = monte_carlo(_family(), trials=50)
    for item in out["assumptions"]:
        assert item["label"] in ("conservative", "optimistic", "neutral")
    names = [a["name"] for a in out["assumptions"]]
    assert "Independent draws" in names and "Fixed random seed" in names


def test_default_1000_trials_runs_fast():
    start = time.time()
    out = monte_carlo(_family())
    assert out["trials"] == 1000
    assert time.time() - start < 10
