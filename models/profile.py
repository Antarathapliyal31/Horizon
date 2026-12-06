from __future__ import annotations

from datetime import datetime, timezone, timedelta
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------

class Holdings(BaseModel):
    stocks: float = Field(ge=0, le=100)
    bonds: float = Field(ge=0, le=100)
    cash: float = Field(ge=0, le=100)

    @model_validator(mode="after")
    def must_sum_to_100(self) -> Holdings:
        total = self.stocks + self.bonds + self.cash
        if abs(total - 100.0) > 0.01:
            raise ValueError(f"Holdings must sum to 100 (got {total:.2f})")
        return self


class Member(BaseModel):
    name: str
    age: int = Field(ge=18, le=100)
    annual_income: float = Field(ge=0)
    bonus: float = Field(default=0.0, ge=0)
    retirement_age: int = Field(le=80)
    ss_estimate: Optional[float] = Field(default=None, ge=0)   # at full retirement age
    ss_claim_age: int = Field(default=67, ge=62, le=70)
    plan_end_age: int = Field(default=95, le=110)              # fix 7: capped at 110

    @model_validator(mode="after")
    def validate_age_ordering(self) -> Member:
        if self.retirement_age <= self.age:
            raise ValueError(
                f"retirement_age ({self.retirement_age}) must be later than age ({self.age})"
            )
        # fix 7: plan_end_age must exceed retirement_age
        if self.plan_end_age <= self.retirement_age:
            raise ValueError(
                f"plan_end_age ({self.plan_end_age}) must be greater than "
                f"retirement_age ({self.retirement_age})"
            )
        return self


class Account(BaseModel):
    name: str
    type: Literal["cash", "non_qualified", "qualified", "roth"]
    owner: str                                                  # member name
    balance: float = Field(ge=0)
    rate: Optional[float] = Field(default=None, ge=0.0, le=0.20)   # decimal; cash only
    holdings: Optional[Holdings] = None
    updated_at: Optional[datetime] = None

    @model_validator(mode="after")
    def cash_requires_rate(self) -> Account:
        if self.type == "cash" and self.rate is None:
            raise ValueError("Cash accounts require a rate (0–20%)")
        return self


class Contribution(BaseModel):
    account: str                                                # account name
    employee_pct: float = Field(ge=0, le=100)                  # % of salary
    employer_match_pct: float = Field(default=0.0, ge=0, le=100)     # cents per dollar
    employer_match_cap_pct: float = Field(default=0.0, ge=0, le=100) # cap as % of salary


class Expense(BaseModel):
    name: str
    yearly_amount: float = Field(ge=0)
    start_year: int = Field(ge=1900, le=2150)                  # fix 7: year range
    end_year: Optional[int] = Field(default=None, ge=1900, le=2150)

    @model_validator(mode="after")
    def end_not_before_start(self) -> Expense:
        if self.end_year is not None and self.end_year < self.start_year:
            raise ValueError(
                f"end_year ({self.end_year}) must be >= start_year ({self.start_year})"
            )
        return self


class Goal(BaseModel):
    name: str
    type: Literal["house", "car", "education", "other"]        # fix 6
    target_year: int = Field(ge=1900, le=2150)                 # fix 7: year range
    amount: float = Field(ge=0)
    down_payment_pct: Optional[float] = Field(default=None, ge=0, le=100)
    mortgage_rate: Optional[float] = Field(default=None, ge=0.0, le=0.20)  # fix 5: cap 20%
    mortgage_term_years: Optional[int] = Field(default=None, ge=1, le=50)


DebtType = Literal["mortgage", "student_loan", "car_loan", "credit_card", "other"]


class Debt(BaseModel):
    """A loan the household already has. Payments are fixed dollar amounts
    (they don't grow with inflation); the projection pays them until the
    balance reaches $0."""
    name: str
    type: DebtType
    balance: float = Field(ge=0)                                # amount still owed today
    rate: float = Field(ge=0.0, le=0.40)                       # yearly interest, decimal
    monthly_payment: float = Field(ge=0)

    @model_validator(mode="after")
    def payment_covers_interest(self) -> Debt:
        if self.balance > 0 and self.monthly_payment <= self.balance * self.rate / 12:
            raise ValueError(
                f"Debt '{self.name}': the monthly payment must be more than the monthly "
                f"interest (${self.balance * self.rate / 12:,.0f}), or it never gets paid off"
            )
        return self


def amortize_year(balance: float, rate: float, monthly_payment: float) -> tuple[float, float]:
    """Pay one year of a loan month by month. Returns (paid this year, balance left)."""
    paid = 0.0
    for _ in range(12):
        if balance <= 0.005:
            break
        owed = balance * (1 + rate / 12)
        pay = min(monthly_payment, owed)
        balance = owed - pay
        paid += pay
    return paid, max(balance, 0.0)


def debt_payoff_year(debt: "Debt", start_year: int) -> int:
    """The calendar year the last payment is made (start_year if already $0)."""
    balance, year = debt.balance, start_year
    while balance > 0.005 and year < start_year + 100:
        _, balance = amortize_year(balance, debt.rate, debt.monthly_payment)
        if balance > 0.005:
            year += 1
    return year


class SurplusSaved(BaseModel):
    pct: float = Field(ge=0, le=100)
    account: str                                                # account name


# ---------------------------------------------------------------------------
# 401(k) age-based limit helper  (fix 3)
# Keys match config/assumptions.yaml retirement_limits.k401
# ---------------------------------------------------------------------------
from config.loader import k401_limits as _load_k401_limits  # noqa: E402


def _effective_k401_limit(age: int, limits: dict[str, float]) -> float:
    if 60 <= age <= 63:
        return limits["base"] + limits["catchup_60_63"]
    if age >= 50:
        return limits["base"] + limits["catchup_50_59_64plus"]
    return limits["base"]


# ---------------------------------------------------------------------------
# Risk-tolerance thresholds used by cross-field warnings
# ---------------------------------------------------------------------------
_STOCK_SHARE_RANGES: dict[str, tuple[float, float]] = {
    "conservative": (0.0,  40.0),
    "balanced":     (25.0, 70.0),
    "aggressive":   (55.0, 100.0),
}


# ---------------------------------------------------------------------------
# Root model
# ---------------------------------------------------------------------------

class HouseholdProfile(BaseModel):
    members: list[Member] = Field(min_length=1, max_length=2)
    marital_status: Literal["single", "married"]
    accounts: list[Account] = Field(default_factory=list)
    contributions: list[Contribution] = Field(default_factory=list)
    expenses: list[Expense] = Field(default_factory=list)
    goals: list[Goal] = Field(default_factory=list)
    retirement_spending_goal: Optional[float] = Field(default=None, ge=0)
    risk_tolerance: Optional[Literal["conservative", "balanced", "aggressive"]] = None
    surplus_saved: Optional[SurplusSaved] = None
    # None = never asked (older profiles get one "Do you have any debts?" question);
    # [] = the household said it has no debts.
    debts: Optional[list[Debt]] = None
    # What the home they live in would sell for today, if they own one. Counted in net
    # worth only: it is never spent in the retirement math.
    home_value: Optional[float] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_structure(self) -> HouseholdProfile:
        """fix 4 + fix 7: uniqueness, reference integrity, single => 1 member."""
        # fix 7: single => exactly 1 member
        if self.marital_status == "single" and len(self.members) != 1:
            raise ValueError("marital_status='single' requires exactly 1 member")

        member_names = [m.name for m in self.members]
        account_names = [a.name for a in self.accounts]

        # fix 4: uniqueness
        if len(set(member_names)) != len(member_names):
            raise ValueError("Member names must be unique")
        if len(set(account_names)) != len(account_names):
            raise ValueError("Account names must be unique")
        debt_names = [d.name for d in self.debts or []]
        if len(set(debt_names)) != len(debt_names):
            raise ValueError("Debt names must be unique")

        member_name_set = set(member_names)
        account_name_set = set(account_names)

        # fix 4: account.owner must be a known member
        for acct in self.accounts:
            if acct.owner not in member_name_set:
                raise ValueError(
                    f"Account '{acct.name}': owner '{acct.owner}' is not a member name"
                )

        # fix 4: contribution.account must be a known account
        for contrib in self.contributions:
            if contrib.account not in account_name_set:
                raise ValueError(
                    f"Contribution references unknown account '{contrib.account}'"
                )

        # fix 4: surplus_saved.account must be a known account
        if self.surplus_saved and self.surplus_saved.account not in account_name_set:
            raise ValueError(
                f"surplus_saved references unknown account '{self.surplus_saved.account}'"
            )

        return self

    @model_validator(mode="after")
    def apply_house_purchase_rent_rule(self) -> HouseholdProfile:
        """fix 6: use goal.type == 'house', not goal name."""
        house_years = {g.target_year for g in self.goals if g.type == "house"}
        if not house_years:
            return self
        purchase_year = min(house_years)
        for expense in self.expenses:
            if "rent" in expense.name.lower():
                if expense.end_year is None or expense.end_year > purchase_year:
                    expense.end_year = purchase_year
        return self

    # ------------------------------------------------------------------
    # Cross-field warnings — not validation errors; returned as strings.
    # k401_limits: keys base / catchup_50_59_64plus / catchup_60_63.
    #              Defaults to 2026 IRS Notice 2025-67 values.
    # current_year: injectable for testing; defaults to today's year.
    # ------------------------------------------------------------------
    def cross_field_warnings(
        self,
        k401_limits: dict[str, float] | None = None,
        current_year: int | None = None,
    ) -> list[str]:
        limits = k401_limits or _load_k401_limits()
        year = current_year or datetime.now(timezone.utc).year
        result: list[str] = []

        # fix 2: only expenses active in current_year
        active_expenses = [
            e for e in self.expenses
            if e.start_year <= year and (e.end_year is None or e.end_year >= year)
        ]
        total_income = sum(m.annual_income + m.bonus for m in self.members)
        # loan payments count as money going out too
        total_active = (sum(e.yearly_amount for e in active_expenses)
                        + sum(d.monthly_payment * 12 for d in self.debts or [] if d.balance > 0))

        # Expenses exceed income
        if total_income > 0 and total_active > total_income:
            result.append(
                f"Annual expenses (${total_active:,.0f}) exceed income (${total_income:,.0f})."
            )

        # Emergency fund below 3 months of active expenses
        cash_balance = sum(a.balance for a in self.accounts if a.type == "cash")
        monthly_active = total_active / 12
        if monthly_active > 0 and cash_balance < monthly_active * 3:
            result.append(
                f"Emergency fund (${cash_balance:,.0f}) is below 3 months of expenses "
                f"(${monthly_active * 3:,.0f})."
            )

        # Married but only one income listed
        if self.marital_status == "married" and len(self.members) == 2:
            if min(m.annual_income for m in self.members) == 0:
                result.append("Married household has only one income listed.")

        # fix 3: 401(k) employee contribution vs age-based IRS limit
        for contrib in self.contributions:
            acct = next((a for a in self.accounts if a.name == contrib.account), None)
            if acct and acct.type == "qualified":
                member = next((m for m in self.members if m.name == acct.owner), None)
                if member:
                    limit = _effective_k401_limit(member.age, limits)
                    employee_dollars = member.annual_income * contrib.employee_pct / 100
                    if employee_dollars > limit:
                        result.append(
                            f"401(k) employee contribution for {member.name} "
                            f"(${employee_dollars:,.0f}) exceeds the ${limit:,.0f} IRS limit."
                        )

        # Holdings unclassified on investment accounts
        investment_accounts = [
            a for a in self.accounts
            if a.type in ("non_qualified", "qualified", "roth")
        ]
        unclassified = [a for a in investment_accounts if a.holdings is None]
        if unclassified:
            result.append(
                f"Holdings not classified for: {', '.join(a.name for a in unclassified)}."
            )

        # Balances not updated in 6+ months
        now = datetime.now(timezone.utc)
        stale = []
        for a in self.accounts:
            if a.updated_at is None:
                continue
            ua = a.updated_at
            if ua.tzinfo is None:
                ua = ua.replace(tzinfo=timezone.utc)
            if (now - ua) > timedelta(days=183):
                stale.append(a.name)
        if stale:
            result.append(f"Balances not updated in 6+ months: {', '.join(stale)}.")

        # fix 1: risk tolerance — denominator is classified balances only
        if self.risk_tolerance and investment_accounts:
            classified = [a for a in investment_accounts if a.holdings is not None]
            classified_balance = sum(a.balance for a in classified)
            if classified and classified_balance > 0:
                weighted_stocks = (
                    sum(a.balance * a.holdings.stocks for a in classified)
                    / classified_balance
                )
                lo, hi = _STOCK_SHARE_RANGES[self.risk_tolerance]
                if not (lo <= weighted_stocks <= hi):
                    result.append(
                        f"Risk tolerance is '{self.risk_tolerance}' but actual stock "
                        f"allocation is {weighted_stocks:.0f}% — outside the expected "
                        f"{lo:.0f}–{hi:.0f}% range."
                    )

        # Surplus saved is 0%
        if self.surplus_saved is not None and self.surplus_saved.pct == 0:
            result.append("Surplus saved before retirement is 0%.")

        return result
