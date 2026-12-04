"""
tools/monte_carlo.py — "How likely is it that our money lasts?"

Runs the SAME engine as retirement_projection, 1,000 times. The only
difference: each simulated year gets a random stock return, bond return and
inflation rate instead of fixed averages.

  outer loop: trials (1,000 by default)
  inner loop: engine.simulate() walks every year from today to the plan end,
              using that trial's random rates

Random draws are independent of each other (a simplification shown to the user)
and come from a FIXED seed, so the same profile always gives the same result.

Outputs:
  - success rate: share of trials where every retirement year is fully covered
  - coverage buckets: 90-100%, 65-89%, under 65% of the retirement need covered
  - fan chart: 10th/30th/50th/70th/90th percentile balances for every year
  - median age the money runs out, in the trials that fail
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from config.loader import load_assumptions
from models.profile import HouseholdProfile
from tools.assumptions import assumption_list
from tools.engine import Settings, YearRates, plan_end_year, settings_from_config, simulate


def _trial_coverage(sim) -> float:
    """Share of the total retirement need (after Social Security) that was paid."""
    need = sum(y["need_from_savings"] for y in sim.years if y["phase"] == "retirement")
    unmet = sum(y["unmet"] for y in sim.years if y["phase"] == "retirement")
    if need <= 0:
        return 1.0
    return max(0.0, 1.0 - unmet / need)


def monte_carlo(
    profile: HouseholdProfile,
    start_year: int = 2026,
    settings: Optional[Settings] = None,
    trials: Optional[int] = None,
    seed: Optional[int] = None,
) -> dict:
    if profile.retirement_spending_goal is None:
        raise ValueError("retirement_spending_goal is required for Monte Carlo")
    settings = settings or settings_from_config()
    mc_cfg = load_assumptions()["monte_carlo"]
    trials = int(trials or mc_cfg["trials"])
    seed = int(mc_cfg["seed"] if seed is None else seed)
    vol = mc_cfg["volatility"]
    percentiles = [int(p) for p in mc_cfg["percentiles"]]

    n_years = plan_end_year(profile, start_year) - start_year + 1

    # All random numbers are drawn up front from one seeded generator:
    # same seed + same profile -> identical results every run.
    rng = np.random.default_rng(seed)
    stock = rng.normal(settings.stock_return, vol["stocks_stdev"], (trials, n_years))
    bond = rng.normal(settings.bond_return, vol["bonds_stdev"], (trials, n_years))
    infl = rng.normal(settings.inflation, vol["inflation_stdev"], (trials, n_years))
    # A single year can't lose more than everything
    stock = np.maximum(stock, -0.99)
    bond = np.maximum(bond, -0.99)

    totals_future = np.zeros((trials, n_years))
    totals_today = np.zeros((trials, n_years))
    coverage = np.zeros(trials)
    failed_years: list[Optional[int]] = []
    pre_retirement_unfunded = 0
    years = None
    retirement_year = None

    for t in range(trials):
        s_t, b_t, i_t = stock[t], bond[t], infl[t]
        sim = simulate(
            profile, settings, start_year,
            rates=lambda k, s_t=s_t, b_t=b_t, i_t=i_t: YearRates(
                float(s_t[k]), float(b_t[k]), float(i_t[k])),
        )
        if years is None:
            years = [y["year"] for y in sim.years]
            retirement_year = sim.retirement_year
        totals_future[t] = [y["total_balance"] for y in sim.years]
        totals_today[t] = [y["total_balance_today"] for y in sim.years]
        coverage[t] = _trial_coverage(sim)
        failed_years.append(sim.depleted_year)
        if sim.unfunded_shortages:
            pre_retirement_unfunded += 1

    successes = sum(1 for y in failed_years if y is None)
    fully_covered = successes
    b_90_100 = int(np.sum(coverage >= 0.90))
    b_65_89 = int(np.sum((coverage >= 0.65) & (coverage < 0.90)))
    b_under_65 = int(np.sum(coverage < 0.65))

    # Median age the money runs out, in failed trials, for each member
    fail_years = [y for y in failed_years if y is not None]
    runout_ages = None
    if fail_years:
        median_year = int(np.median(fail_years))
        k = median_year - start_year
        runout_ages = {m.name: m.age + k for m in profile.members}

    fan_today = {str(p): np.percentile(totals_today, p, axis=0).tolist() for p in percentiles}
    fan_future = {str(p): np.percentile(totals_future, p, axis=0).tolist() for p in percentiles}

    assumptions = assumption_list(settings) + [
        {"name": "Market ups and downs", "label": "neutral",
         "value": (f"{trials:,} simulated futures; yearly swings of about ±{vol['stocks_stdev']:.0%} "
                   f"for stocks, ±{vol['bonds_stdev']:.0%} for bonds, "
                   f"±{vol['inflation_stdev']:.1%} for inflation")},
        {"name": "Independent draws", "label": "optimistic",
         "value": ("Stocks, bonds and inflation move independently; in real crises they can "
                   "fall together (as in 2022), and real markets have more extreme years")},
        {"name": "Fixed random seed", "label": "neutral",
         "value": f"Seed {seed}, so the same inputs always give the same result"},
    ]

    return {
        "tool": "monte_carlo",
        "trials": trials,
        "seed": seed,
        "retirement_year": retirement_year,
        "success_rate": successes / trials,
        "successful_trials": successes,
        "fully_covered_trials": fully_covered,
        "coverage_buckets": {
            "90_100": {"trials": b_90_100, "share": b_90_100 / trials},
            "65_89": {"trials": b_65_89, "share": b_65_89 / trials},
            "under_65": {"trials": b_under_65, "share": b_under_65 / trials},
        },
        "median_runout_ages_in_failed_trials": runout_ages,
        "share_with_unfunded_pre_retirement_shortage": pre_retirement_unfunded / trials,
        "fan_chart": {
            "years": years,
            "percentiles": percentiles,
            "today_dollars": fan_today,
            "future_dollars": fan_future,
        },
        "assumptions": assumptions,
    }
