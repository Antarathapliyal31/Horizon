"""
scripts/demo_seed.py — turn 3 households from the WealthSchema "household-samples"
dataset (Hugging Face) into Horizon profiles for the demo users.

The dataset is evaluation-only, so it is NOT in this repo: download it into the
gitignored data/ folder and pass its path. Only this script is committed.

    python -m scripts.demo_seed data/raw/household-samples/<file>.jsonl --dry-run
    python -m scripts.demo_seed data/raw/household-samples/<file>.jsonl

Demo users are created by hand in Supabase (Authentication > Add user); their
logins live in .env as DEMO_USER1_EMAIL / DEMO_USER1_PASSWORD ... DEMO_USER3_*.
The script signs in as each one with the publishable key, takes the user_id from
that auth session (never typed in), and saves the profile through
horizon/db/writer.py (the horizon_writer role). No service role key anywhere.

How the dataset becomes a profile (every choice is a constant below):
  * Dollar amounts in the free sample are bands ("$50k–$100k"). Salary, bonus,
    balances and goal amounts use the MIDPOINT.
  * Two bands are too wide to use as-is, so they are derived from exact fields:
      - living expenses: set so the household's savings rate matches the dataset's
        exact savings_rate_pct (take-home from our own tax engine, minus loan
        payments, minus savings);
      - mortgage payment: standard amortization of the balance over the loan's
        remaining term at its exact interest rate.
  * Social Security uses the LOW end of its monthly band (the only value the data
    guarantees; conservative).
  * Not in the dataset, so fixed defaults: names, 401(k) contribution and match,
    retirement spending goal (80% of current living expenses), 50% of the surplus
    saved, credit card rate and payoff.
  * Home value: the primary residence's estimated value (midpoint), if any.
  * Not storable in our profile, so skipped: car values, HSA and 529 accounts,
    dependents (and a house goal when they already have a mortgage).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Optional

from models.profile import (Account, Contribution, Debt, Expense, Goal, Holdings,
                            HouseholdProfile, Member, SurplusSaved)
from tools.engine import annual_mortgage_payment, settings_from_config, simulate

# Which households, who logs in as each, and the names we give them
# (the dataset removed names).
DEMO_HOUSEHOLDS: dict[str, dict] = {
    "F-01": {"env": "DEMO_USER1", "names": ["Maya"]},             # new grad, single
    "A-01": {"env": "DEMO_USER2", "names": ["Daniel", "Grace"]},  # young family
    "H-01": {"env": "DEMO_USER3", "names": ["Elena", "Marcus"]},  # affluent couple
}

# Defaults for what the dataset doesn't have
EMPLOYEE_401K_PCT = 6.0
EMPLOYER_MATCH_PCT = 50.0          # cents per dollar ...
EMPLOYER_MATCH_CAP_PCT = 6.0       # ... on the first 6% of salary
RETIREMENT_SPENDING_SHARE = 0.80   # of current living expenses (today's dollars)
SURPLUS_SAVED_PCT = 50.0
CREDIT_CARD_RATE = 0.22            # the dataset gives no card rate
CREDIT_CARD_PAYOFF_MONTHS = 36
OTHER_LOAN_PAYMENT_BAND = "<$1k"   # student/auto payments are banded; midpoint used
MIN_LIVING_EXPENSES = 12_000.0     # floor, so a negative savings rate can't go absurd
DEFAULT_RETIREMENT_AGE = 65

RISK_MAP = {
    "conservative": "conservative", "moderate_conservative": "conservative",
    "moderate": "balanced",
    "moderate_aggressive": "aggressive", "aggressive": "aggressive",
}
DEBT_SOURCES = (  # (liabilities key, our type, our name)
    ("mortgage_loans", "mortgage", "Mortgage"),
    ("student_loans", "student_loan", "Student loans"),
    ("auto_loans", "car_loan", "Car loan"),
    ("credit_cards", "credit_card", "Credit card"),
)


# ---------------------------------------------------------------------------
# Bands
# ---------------------------------------------------------------------------

_UNIT = {"k": 1_000, "M": 1_000_000}
_BAND = re.compile(r"^\$(\d+(?:\.\d+)?)([kM])\s*[–-]\s*\$(\d+(?:\.\d+)?)([kM])$")


def band_range(value) -> Optional[tuple[float, float]]:
    """'$50k–$100k' -> (50000, 100000); '<$1k' -> (0, 1000); exact numbers -> (n, n)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value), float(value)
    if not isinstance(value, str):
        return None
    s = value.strip()
    if s == "<$1k":
        return 0.0, 1_000.0
    m = _BAND.match(s)
    if not m:
        return None          # e.g. "negative"
    return float(m[1]) * _UNIT[m[2]], float(m[3]) * _UNIT[m[4]]


def midpoint(value) -> float:
    r = band_range(value)
    return 0.0 if r is None else (r[0] + r[1]) / 2


def low_end(value) -> float:
    r = band_range(value)
    return 0.0 if r is None else r[0]


# ---------------------------------------------------------------------------
# Mapping one household
# ---------------------------------------------------------------------------

def load_records(path: Path) -> dict[str, dict]:
    """archetype_id -> parsed household_json. Accepts .jsonl/.json or .parquet."""
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq          # only needed for parquet files
        rows = pq.read_table(path).to_pylist()
    else:
        text = path.read_text(encoding="utf-8").strip()
        rows = json.loads(text) if text.startswith("[") else \
            [json.loads(line) for line in text.splitlines() if line.strip()]
    out = {}
    for row in rows:
        h = row["household_json"]
        out[row["archetype_id"]] = json.loads(h) if isinstance(h, str) else h
    return out


def _retirement_year(h: dict) -> Optional[int]:
    for g in h.get("goals", []):
        if g.get("goal_type") == "retirement" and g.get("target_date"):
            return int(str(g["target_date"])[:4])
    return None


def _members(h: dict, names: list[str], current_year: int) -> list[Member]:
    adults = [m for m in h["members"] if m.get("role") != "dependent"][:2]
    primary_ret = DEFAULT_RETIREMENT_AGE
    ret_year = _retirement_year(h)
    if ret_year is not None:
        primary_ret = adults[0]["age"] + (ret_year - current_year)
    members = []
    for i, (m, name) in enumerate(zip(adults, names)):
        # the retirement goal's date belongs to the primary; the spouse retires at the
        # same AGE (their own 65th, say), not the same year
        ret_age = primary_ret if i == 0 else max(primary_ret, m["age"] + 1)
        members.append(Member(
            name=name, age=m["age"],
            annual_income=midpoint(m.get("base_salary")),
            bonus=midpoint(m.get("bonus_actual_last_yr")),
            retirement_age=min(ret_age, 80),
            ss_estimate=low_end(m.get("social_security_projected_age_67")) * 12 or None,
        ))
    return members


def _holdings(h: dict) -> Optional[Holdings]:
    share = (h.get("longitudinal", {}).get("methodology", {}) or {}).get("baseEquityShare")
    if not isinstance(share, (int, float)):
        return None
    stocks = round(float(share) * 100, 1)
    return Holdings(stocks=stocks, bonds=round(100 - stocks, 1), cash=0)


def _accounts(h: dict, members: list[Member], cash_rate: float) -> list[Account]:
    a = h["assets"]
    owner_of = {f"M-00{i + 1}": m.name for i, m in enumerate(members)}
    first = members[0].name
    holdings = _holdings(h)
    accounts: list[Account] = []
    cash = sum(midpoint(x["balance"]) for x in a.get("checking_accounts", []) +
               a.get("savings_accounts", []))
    if cash:
        accounts.append(Account(name="Cash savings", type="cash", owner=first,
                                balance=cash, rate=cash_rate))
    brokerage = sum(midpoint(x["balance"]) for x in a.get("brokerage_accounts", []))
    accounts.append(Account(name="Brokerage", type="non_qualified", owner=first,
                            balance=brokerage, holdings=holdings))
    kinds = {"401k_traditional": ("401(k)", "qualified"),
             "traditional_ira": ("IRA", "qualified"),
             "roth_ira": ("Roth IRA", "roth")}
    for x in a.get("retirement_accounts", []):
        if x.get("account_type") not in kinds:
            continue
        label, typ = kinds[x["account_type"]]
        owner = owner_of.get(x.get("owner"), first)
        accounts.append(Account(name=f"{owner}'s {label}", type=typ, owner=owner,
                                balance=midpoint(x["balance"]), holdings=holdings))
    return accounts


def _debts(h: dict, current_year: int) -> list[Debt]:
    debts: list[Debt] = []
    for key, typ, name in DEBT_SOURCES:
        items = h.get("liabilities", {}).get(key) or []
        for n, x in enumerate(items, start=1):
            balance = midpoint(x.get("current_balance", x.get("balance")))
            if balance <= 0:
                continue
            if typ == "mortgage":
                rate = float(x["interest_rate"])
                left = max(int(x.get("term_years", 30)) - (current_year - int(
                    x.get("origination_year", current_year))), 1)
                payment = annual_mortgage_payment(balance, rate, left) / 12
            elif typ == "credit_card":
                rate = CREDIT_CARD_RATE
                m = rate / 12                       # paid off over CREDIT_CARD_PAYOFF_MONTHS
                payment = balance * m / (1 - (1 + m) ** -CREDIT_CARD_PAYOFF_MONTHS)
            else:
                rate = float(x.get("interest_rate", 0.0))
                payment = midpoint(x.get("monthly_payment", OTHER_LOAN_PAYMENT_BAND))
                payment = max(payment, balance * rate / 12 * 1.5)   # must beat the interest
            label = name if len(items) == 1 else f"{name} {n}"
            debts.append(Debt(name=label, type=typ, balance=round(balance, 2),
                              rate=rate, monthly_payment=round(payment, 2)))
    return debts


def _goals(h: dict, current_year: int, has_mortgage: bool) -> list[Goal]:
    goals = []
    for g in h.get("goals", []):
        kind = {"education_funding": "education", "home_purchase": "house"}.get(
            g.get("goal_type"))
        if kind is None or (kind == "house" and has_mortgage):
            continue
        year = int(str(g["target_date"])[:4])
        amount = midpoint(g.get("target_amount")) - midpoint(g.get("current_progress"))
        if year > current_year and amount > 0:
            goals.append(Goal(name="College" if kind == "education" else "Home",
                              type=kind, target_year=year, amount=round(amount, 2)))
    return goals


def map_household(h: dict, names: list[str], current_year: int) -> HouseholdProfile:
    """One dataset household -> a validated HouseholdProfile (raises if it can't fit)."""
    settings = settings_from_config()
    members = _members(h, names, current_year)
    married = len(members) == 2
    accounts = _accounts(h, members, settings.cash_default)
    contributions = [
        Contribution(account=a.name, employee_pct=EMPLOYEE_401K_PCT,
                     employer_match_pct=EMPLOYER_MATCH_PCT,
                     employer_match_cap_pct=EMPLOYER_MATCH_CAP_PCT)
        for a in accounts if a.name.endswith("401(k)")
        and next(m for m in members if m.name == a.owner).annual_income > 0
    ]
    debts = _debts(h, current_year)
    risk = RISK_MAP.get((h.get("behavioral_profile") or {}).get("risk_tolerance_label"))
    homes = [midpoint(r.get("estimated_value")) for r in h.get("assets", {}).get("real_estate", [])
             if r.get("property_type") == "primary_residence"]
    base = HouseholdProfile(
        members=members, marital_status="married" if married else "single",
        accounts=accounts, contributions=contributions, debts=debts,
        goals=_goals(h, current_year, any(d.type == "mortgage" for d in debts)),
        risk_tolerance=risk,
        surplus_saved=SurplusSaved(pct=SURPLUS_SAVED_PCT, account="Brokerage"),
        home_value=homes[0] if homes else None,
    )

    # Living expenses: match the dataset's exact savings rate in the first year.
    first = simulate(base, settings, current_year, end_year=current_year).years[0]
    savings_rate = float(h.get("cash_flow", {}).get("savings_rate_pct") or 0.0) / 100
    living = first["take_home"] - first["debt_payments"] - savings_rate * first["gross_income"]
    living = round(max(living, MIN_LIVING_EXPENSES), -2)

    return HouseholdProfile.model_validate({
        **base.model_dump(),
        "expenses": [Expense(name="Living expenses", yearly_amount=living,
                             start_year=current_year).model_dump()],
        "retirement_spending_goal": round(living * RETIREMENT_SPENDING_SHARE, -2),
    })


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _summary(aid: str, p: HouseholdProfile) -> str:
    who = " and ".join(f"{m.name} ({m.age}, retires {m.retirement_age})" for m in p.members)
    lines = [f"{aid}: {who}",
             f"  income ${sum(m.annual_income + m.bonus for m in p.members):,.0f}, "
             f"living expenses ${p.expenses[0].yearly_amount:,.0f}, "
             f"retirement goal ${p.retirement_spending_goal:,.0f}, risk {p.risk_tolerance}",
             f"  accounts ${sum(a.balance for a in p.accounts):,.0f} in {len(p.accounts)}, "
             f"home ${p.home_value or 0:,.0f}, "
             f"debts ${sum(d.balance for d in p.debts or []):,.0f}: "
             + ", ".join(f"{d.name} ${d.balance:,.0f} @ {d.rate:.2%}, ${d.monthly_payment:,.0f}/mo"
                         for d in p.debts or []),
             f"  goals: " + (", ".join(f"{g.name} ${g.amount:,.0f} in {g.target_year}"
                                       for g in p.goals) or "none")]
    for w in p.cross_field_warnings(current_year=CURRENT_YEAR):
        lines.append(f"  warning: {w}")
    return "\n".join(lines)


CURRENT_YEAR = 2026


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("path", type=Path, help="the downloaded dataset file (.jsonl or .parquet)")
    ap.add_argument("--dry-run", action="store_true", help="map and print, don't save")
    args = ap.parse_args(argv)

    records = load_records(args.path)
    profiles = {}
    for aid, cfg in DEMO_HOUSEHOLDS.items():
        if aid not in records:
            print(f"{aid}: not in the file", file=sys.stderr)
            return 1
        profiles[aid] = map_household(records[aid], cfg["names"], CURRENT_YEAR)
        print(_summary(aid, profiles[aid]), end="\n\n")
    if args.dry_run:
        print("Dry run: nothing saved.")
        return 0

    from dotenv import load_dotenv
    from supabase import create_client

    from horizon.db.writer import save_profile
    load_dotenv()
    for aid, cfg in DEMO_HOUSEHOLDS.items():
        email, password = os.getenv(f"{cfg['env']}_EMAIL"), os.getenv(f"{cfg['env']}_PASSWORD")
        if not email or not password:
            print(f"{aid}: set {cfg['env']}_EMAIL and {cfg['env']}_PASSWORD in .env",
                  file=sys.stderr)
            return 1
        client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_PUBLISHABLE_KEY"])
        session = client.auth.sign_in_with_password({"email": email, "password": password})
        user_id = session.user.id                   # rule 4: from the auth session only
        save_profile(user_id=user_id, profile=profiles[aid], source="intake",
                     changes=[{"field": "profile", "old_value": None,
                               "new_value": f"demo seed from household-samples {aid}"}])
        client.auth.sign_out()
        print(f"{aid}: saved for {email}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
