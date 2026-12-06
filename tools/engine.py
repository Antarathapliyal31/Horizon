"""
tools/engine.py — the one year-by-year simulation that every finance tool shares.

balance_sheet, cash_flow and retirement_projection call it with FIXED rates.
monte_carlo (step 5) will call the exact same function with RANDOM rates per
year. Same math either way, which is what keeps the numbers consistent.

Pure Python. No LLM, no database. Input is a validated HouseholdProfile.

Year order (k = 0 is the current year, amounts in today's dollars):
  Working years (someone still earning):
    1. grow every account for the year
    2. add income (salaries grow with raises), pay taxes
    3. add 401(k)/Roth contributions (employee + employer match)
    4. pay expenses, goals (down payment), mortgage, existing loan payments
    5. surplus -> save `surplus_saved.pct` of it, rest is spent
       shortage -> draw from cash, then brokerage; anything left is UNFUNDED
  Retirement years (everyone has retired):
    1. withdraw this year's need (spending goal + mortgage + goals + loan
       payments - Social Security) in order cash -> brokerage -> 401(k) -> Roth
    2. grow what is left
  Withdrawing before growth in retirement is the conservative order.

The saving-phase formula matches the Northwestern check in CLAUDE.md:
  balance = balance * (1 + r) + salary * (employee% + match%);  salary *= (1 + raise)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Optional

from config.loader import load_assumptions
from models.profile import HouseholdProfile, _effective_k401_limit, amortize_year
from config.loader import k401_limits as _k401_limits

INVESTED_TYPES = ("non_qualified", "qualified", "roth")
# Retirement withdrawal order: cash -> brokerage -> pre-tax -> Roth (tax-smart)
WITHDRAWAL_ORDER = ("cash", "non_qualified", "qualified", "roth")
# Before retirement, shortages may only be covered by money you can reach
# without penalties.
PRE_RETIREMENT_SOURCES = ("cash", "non_qualified")


# ---------------------------------------------------------------------------
# Settings (all numbers come from config/assumptions.yaml, never hardcoded)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Settings:
    stock_return: float
    bond_return: float
    cash_default: float
    inflation: float
    raise_rate: float
    ss_haircut: float
    full_retirement_age: int
    default_holdings: tuple[float, float, float]   # stocks, bonds, cash (%)
    payroll_rate: float
    state_rate: float
    withdrawal_tax_rate: float
    scenario: str = "conservative"


def settings_from_config(scenario: str = "conservative") -> Settings:
    """Build Settings from assumptions.yaml. scenario: 'conservative' | 'optimistic'."""
    if scenario not in ("conservative", "optimistic"):
        raise ValueError("scenario must be 'conservative' or 'optimistic'")
    cfg = load_assumptions()
    infl_key = "default" if scenario == "conservative" else "optimistic"
    dh = cfg["default_holdings"]
    return Settings(
        stock_return=float(cfg["returns"]["stocks"][scenario]),
        bond_return=float(cfg["returns"]["bonds"][scenario]),
        cash_default=float(cfg["returns"]["cash_default"]),
        inflation=float(cfg["inflation"][infl_key]),
        raise_rate=float(cfg["raises"]["default"]),
        ss_haircut=float(cfg["social_security"]["haircut"]),
        full_retirement_age=int(cfg["social_security"]["full_retirement_age"]),
        default_holdings=(float(dh["stocks"]), float(dh["bonds"]), float(dh["cash"])),
        payroll_rate=float(cfg["taxes"]["payroll_rate"]),
        state_rate=float(cfg["taxes"]["state_effective_rate"]),
        withdrawal_tax_rate=float(cfg["taxes"]["retirement_withdrawal_rate"]),
        scenario=scenario,
    )


@dataclass(frozen=True)
class YearRates:
    """Market conditions for one simulated year."""
    stock: float
    bond: float
    inflation: float


RatesFn = Callable[[int], YearRates]   # k (year index) -> rates for that year


def fixed_rates(settings: Settings) -> RatesFn:
    rates = YearRates(settings.stock_return, settings.bond_return, settings.inflation)
    return lambda k: rates


# ---------------------------------------------------------------------------
# Small pure helpers (each unit-tested)
# ---------------------------------------------------------------------------

def federal_tax(taxable_income: float, brackets: list[list], index: float = 1.0) -> float:
    """Progressive federal tax. brackets rows: [upper_limit_or_None, rate].
    `index` scales the thresholds for inflation (the IRS indexes them yearly)."""
    tax, lower = 0.0, 0.0
    for upper, rate in brackets:
        top = float("inf") if upper is None else float(upper) * index
        if taxable_income <= lower:
            break
        tax += (min(taxable_income, top) - lower) * float(rate)
        lower = top
    return tax


def ss_claim_factor(claim_age: int, full_retirement_age: int = 67) -> float:
    """SSA rule: -5/9% per month for the first 36 months early, -5/12% beyond;
    +8% per year of delay after full retirement age. 62 -> 0.70, 67 -> 1.00, 70 -> 1.24."""
    months = (claim_age - full_retirement_age) * 12
    if months >= 0:
        return 1.0 + 0.08 * (months / 12)
    early = -months
    first = min(early, 36)
    rest = max(early - 36, 0)
    return 1.0 - first * (5 / 9) / 100 - rest * (5 / 12) / 100


def annual_mortgage_payment(principal: float, annual_rate: float, years: int) -> float:
    """Standard amortized payment (monthly compounding), returned per year."""
    if principal <= 0:
        return 0.0
    n = years * 12
    if annual_rate == 0:
        return principal / years
    m = annual_rate / 12
    return principal * m / (1 - (1 + m) ** -n) * 12


def account_return(account, settings: Settings, rates: YearRates) -> tuple[float, bool]:
    """Return for one account this year, and whether default holdings were assumed."""
    if account.type == "cash":
        return (account.rate if account.rate is not None else settings.cash_default), False
    if account.holdings is None:
        s, b, c = settings.default_holdings
        assumed = True
    else:
        s, b, c = account.holdings.stocks, account.holdings.bonds, account.holdings.cash
        assumed = False
    r = (s * rates.stock + b * rates.bond + c * settings.cash_default) / 100
    return r, assumed


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

@dataclass
class SimulationResult:
    start_year: int
    retirement_year: int
    plan_end_year: int
    years: list[dict] = field(default_factory=list)
    unfunded_shortages: list[dict] = field(default_factory=list)   # working years
    depleted_year: Optional[int] = None                             # retirement
    default_holdings_used: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def household_retirement_year(profile: HouseholdProfile, start_year: int) -> int:
    """The year the last earning member retires. No earners -> already retired."""
    earners = [m for m in profile.members if m.annual_income + m.bonus > 0]
    if not earners:
        return start_year
    return max(start_year + (m.retirement_age - m.age) for m in earners)


def plan_end_year(profile: HouseholdProfile, start_year: int) -> int:
    """Plan runs until the later of the members' plan end ages."""
    return max(start_year + (m.plan_end_age - m.age) for m in profile.members)


def _withdraw(balances: dict, acct_types: dict, need: float, order: tuple,
              withdrawal_tax_rate: float) -> tuple[float, dict]:
    """Take `need` (after-tax dollars) from accounts in `order`.
    Pre-tax (qualified) withdrawals are grossed up for tax.
    Returns (unmet amount, {account: gross amount withdrawn})."""
    taken: dict[str, float] = {}
    remaining = need
    for t in order:
        for name, typ in acct_types.items():
            if typ != t or remaining <= 1e-9:
                continue
            bal = balances[name]
            if bal <= 0:
                continue
            gross_factor = 1 / (1 - withdrawal_tax_rate) if t == "qualified" else 1.0
            gross_needed = remaining * gross_factor
            gross = min(bal, gross_needed)
            balances[name] = bal - gross
            taken[name] = taken.get(name, 0.0) + gross
            remaining -= gross / gross_factor
    return max(remaining, 0.0), taken


def simulate(
    profile: HouseholdProfile,
    settings: Optional[Settings] = None,
    start_year: int = 2026,
    rates: Optional[RatesFn] = None,
    end_year: Optional[int] = None,
) -> SimulationResult:
    """Run the household year by year from `start_year` to the plan end."""
    settings = settings or settings_from_config()
    rates = rates or fixed_rates(settings)
    cfg = load_assumptions()
    filing = "married_filing_jointly" if profile.marital_status == "married" else "single"
    brackets = cfg["tax_brackets"][filing]
    std_deduction = float(cfg["tax_brackets"]["standard_deduction"][filing])
    k401 = _k401_limits()

    ret_year = household_retirement_year(profile, start_year)
    last_year = end_year if end_year is not None else plan_end_year(profile, start_year)
    result = SimulationResult(start_year, ret_year, last_year)

    balances = {a.name: a.balance for a in profile.accounts}
    acct_types = {a.name: a.type for a in profile.accounts}
    accounts = {a.name: a for a in profile.accounts}
    members = {m.name: m for m in profile.members}
    result.default_holdings_used = [
        a.name for a in profile.accounts if a.type in INVESTED_TYPES and a.holdings is None
    ]

    # Existing debts: fixed nominal monthly payments until each balance is $0
    debt_balances = {d.name: d.balance for d in profile.debts or []}
    debts = {d.name: d for d in profile.debts or []}

    # Mortgages: fixed nominal payment from the purchase year for the loan term
    mortgages: list[tuple[int, int, float]] = []   # (first_year, last_year, payment)

    if profile.retirement_spending_goal is None:
        result.notes.append("No retirement spending goal set; retirement need treated as $0.")

    index = 1.0   # cumulative inflation since start_year (today's dollars -> that year's dollars)
    for k in range(0, last_year - start_year + 1):
        year = start_year + k
        r = rates(k)
        retired = year >= ret_year
        ages = {m.name: m.age + k for m in profile.members}
        row: dict = {"year": year, "ages": ages, "phase": "retirement" if retired else "working"}

        # --- goals and mortgages due this year (both phases) ---
        goal_outflow = 0.0
        for g in profile.goals:
            if g.target_year != year:
                continue
            cost = g.amount * index   # goal amounts are in today's dollars
            if (g.type == "house" and g.down_payment_pct is not None
                    and g.mortgage_rate is not None and g.mortgage_term_years):
                down = cost * g.down_payment_pct / 100
                payment = annual_mortgage_payment(cost - down, g.mortgage_rate, g.mortgage_term_years)
                mortgages.append((year, year + g.mortgage_term_years - 1, payment))
                goal_outflow += down
            else:
                goal_outflow += cost
        mortgage = sum(p for first, last, p in mortgages if first <= year <= last)

        # --- existing loans: pay this year's payments (not inflated: loan payments are fixed) ---
        debt_payments = 0.0
        for name, d in debts.items():
            paid, debt_balances[name] = amortize_year(debt_balances[name], d.rate, d.monthly_payment)
            debt_payments += paid

        # --- Social Security (whoever has reached their claim age) ---
        ss_income = 0.0
        for m in profile.members:
            if m.ss_estimate and ages[m.name] >= m.ss_claim_age:
                ss_income += (m.ss_estimate * ss_claim_factor(m.ss_claim_age, settings.full_retirement_age)
                              * settings.ss_haircut * index)

        if retired:
            # 1) withdraw first (conservative), 2) then grow
            spending = (profile.retirement_spending_goal or 0.0) * index
            need = spending + mortgage + goal_outflow + debt_payments
            net_need = max(need - ss_income, 0.0)
            unmet, taken = _withdraw(balances, acct_types, net_need, WITHDRAWAL_ORDER,
                                     settings.withdrawal_tax_rate)
            if unmet > 0.5 and result.depleted_year is None:
                result.depleted_year = year
            for name in balances:
                ret, _ = account_return(accounts[name], settings, r)
                balances[name] *= (1 + ret)
            row.update(spending=spending, mortgage=mortgage, goal_outflow=goal_outflow,
                       debt_payments=debt_payments, ss_income=ss_income, need_from_savings=net_need,
                       withdrawals=taken, unmet=unmet)
        else:
            # 1) grow
            for name in balances:
                ret, _ = account_return(accounts[name], settings, r)
                balances[name] *= (1 + ret)

            # 2) income (salaries grow with raises; nominal)
            salaries = {
                m.name: (m.annual_income * (1 + settings.raise_rate) ** k
                         if ages[m.name] < m.retirement_age else 0.0)
                for m in profile.members
            }
            bonuses = {
                m.name: (m.bonus * (1 + settings.raise_rate) ** k
                         if ages[m.name] < m.retirement_age else 0.0)
                for m in profile.members
            }
            gross = sum(salaries.values()) + sum(bonuses.values())

            # 3) contributions (employee capped at the indexed IRS limit; match on salary)
            employee_total = pretax_total = employer_total = 0.0
            for c in profile.contributions:
                acct = accounts[c.account]
                owner = members[acct.owner]
                salary = salaries[owner.name]
                if salary <= 0:
                    continue
                employee = salary * c.employee_pct / 100
                if acct.type in ("qualified", "roth"):
                    employee = min(employee, _effective_k401_limit(ages[owner.name], k401) * index)
                match = salary * min(c.employee_pct, c.employer_match_cap_pct) / 100 \
                    * c.employer_match_pct / 100
                balances[c.account] += employee + match
                employee_total += employee
                employer_total += match
                if acct.type == "qualified":
                    pretax_total += employee

            # 4) taxes (simplified, see assumptions)
            taxable = max(gross - pretax_total - std_deduction * index, 0.0)
            fed = federal_tax(taxable, brackets, index)
            payroll = gross * settings.payroll_rate
            state = max(gross - pretax_total, 0.0) * settings.state_rate
            taxes = fed + payroll + state

            # 5) expenses active this year, in today's dollars grown by inflation
            expenses = sum(
                e.yearly_amount * index for e in profile.expenses
                if e.start_year <= year and (e.end_year is None or year <= e.end_year)
            )

            take_home = gross - taxes - employee_total + ss_income
            surplus = take_home - expenses - goal_outflow - mortgage - debt_payments
            saved = funded = unfunded = 0.0
            if surplus >= 0:
                if profile.surplus_saved is not None:
                    saved = surplus * profile.surplus_saved.pct / 100
                    balances[profile.surplus_saved.account] += saved
            else:
                unmet, taken = _withdraw(balances, acct_types, -surplus,
                                         PRE_RETIREMENT_SOURCES, settings.withdrawal_tax_rate)
                funded = -surplus - unmet
                unfunded = unmet
                if unfunded > 0.5:
                    result.unfunded_shortages.append(
                        {"year": year, "shortage": -surplus, "covered_by_savings": funded,
                         "unfunded": unfunded})
            row.update(gross_income=gross, taxes=taxes, federal_tax=fed, payroll_tax=payroll,
                       state_tax=state, employee_contributions=employee_total,
                       employer_contributions=employer_total, ss_income=ss_income,
                       expenses=expenses, goal_outflow=goal_outflow, mortgage=mortgage,
                       debt_payments=debt_payments, take_home=take_home, surplus=surplus, surplus_saved=saved,
                       shortage_covered_by_savings=funded, unfunded_shortage=unfunded)

        # end-of-year snapshot
        index *= (1 + r.inflation)
        total = sum(balances.values())
        row.update(balances=dict(balances), total_balance=total,
                   debts_remaining=sum(debt_balances.values()),
                   total_balance_today=total / index, inflation_index=index)
        result.years.append(row)

    return result


def with_overrides(settings: Settings, **changes) -> Settings:
    """Copy settings with selected fields changed (used by what-if later)."""
    return replace(settings, **changes)
