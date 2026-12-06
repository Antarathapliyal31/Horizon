"""
horizon/intake/fields.py — the new-customer form, as wizard pages.

Each Field = one box on screen. It knows:
  - its input type (text, whole number, money, percent, dropdown), so the UI
    can draw the right widget without guessing,
  - the SAME Pydantic field rule as models/profile.py (no duplicated limits),
  - a one-sentence message shown under the box when the value is wrong.

Pages group fields ("About you", "Savings", ...). Some pages only appear in
some cases: the partner page only if married, the 401(k) page only if the
first member has an income, the debts page only if they said they have debts.

build_profile() turns a complete set of answers into a validated HouseholdProfile.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Annotated, Any, Callable, Literal, Optional

from pydantic import Field as PydField, TypeAdapter, ValidationError

from config.loader import load_assumptions
from models.profile import (
    Account, Contribution, Debt, Expense, Goal, HouseholdProfile, Member, SurplusSaved,
)

Kind = Literal["text", "int", "year", "money", "percent", "choice"]


class FieldError(ValueError):
    """Raised with a one-sentence, user-facing reason."""


def _field_adapter(model, name: str) -> TypeAdapter:
    info = model.model_fields[name]
    return TypeAdapter(Annotated[info.annotation, info])


@dataclass(frozen=True)
class Field:
    id: str
    label: Callable[[dict], str]                    # may use earlier answers (names)
    kind: Kind
    hint: str                                       # shown under the box on a bad value
    adapter: Optional[TypeAdapter] = None           # Pydantic field rules
    options: tuple[tuple[str, str], ...] = ()       # dropdowns: (stored value, label)
    help: str = ""                                  # small grey text under the box
    group: str = ""                                 # boxes with the same group share a row
    optional: bool = False                          # blank is a valid answer (saved as None)
    default: Any = None                             # pre-filled in the box (user can change it)

    def validate(self, value: Any) -> Any:
        if value is None or (isinstance(value, str) and not value.strip()):
            if self.optional:
                return None
            raise FieldError(self.hint)
        if isinstance(value, bool):                 # True/False is never a valid answer
            raise FieldError(self.hint)
        if self.kind == "text":
            if not isinstance(value, str) or len(value.strip()) > 40:
                raise FieldError(self.hint)
            value = value.strip()
        if self.kind == "choice" and value not in {v for v, _ in self.options}:
            raise FieldError(self.hint)
        if self.kind in ("int", "year") and isinstance(value, float):
            if not value.is_integer():
                raise FieldError(self.hint)
            value = int(value)
        if self.adapter is not None:
            try:
                return self.adapter.validate_python(value)
            except ValidationError:
                raise FieldError(self.hint)
        return value


@dataclass(frozen=True)
class Page:
    id: str
    title: str
    fields: tuple[Field, ...]
    applies: Callable[[dict], bool] = lambda a: True

    @property
    def field_ids(self) -> list[str]:
        return [f.id for f in self.fields]

    @property
    def required_ids(self) -> list[str]:
        """Boxes that must have an answer before the page counts as done (optional
        boxes, like Social Security, never send someone back to a page)."""
        return [f.id for f in self.fields if not f.optional]


def _has_debts(a: dict) -> bool:
    return a.get("has_debts") == "yes"


def _has_goals(a: dict) -> bool:
    return a.get("has_goals") == "yes"


def _married(a: dict) -> bool:
    return a.get("marital_status") == "married"


def _has_income(a: dict) -> bool:
    return (a.get("m0_income") or 0) > 0


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _partner(a: dict) -> str:
    return a.get("m1_name") or "your partner"


_money = TypeAdapter(Annotated[float, Account.model_fields["balance"]])
_pct = _field_adapter(Contribution, "employee_pct")
_rate_pct = TypeAdapter(Annotated[float, PydField(ge=0, le=40)])   # Debt.rate is 0-0.40

YES_NO = (("yes", "Yes"), ("no", "No"))
# (stored type, name in the profile, label on the form)
DEBT_TYPES = (
    ("mortgage", "Mortgage", "Mortgage"),
    ("student_loan", "Student loans", "Student loans"),
    ("car_loan", "Car loan", "Car loan"),
    ("credit_card", "Credit cards and other", "Credit cards and other loans"),
)


def _ss_field(i: int) -> Field:
    who = (lambda a: "Your") if i == 0 else (lambda a: _cap(f"{_partner(a)}'s"))
    return Field(f"m{i}_ss_monthly",
                 lambda a, w=who: f"{w(a)} estimated Social Security at 67, per month (optional)",
                 "money", "Please enter a monthly amount of 0 or more, or leave it blank.", _money,
                 help="Shown on your statement at ssa.gov/myaccount. Leave blank if you're not "
                      "sure: Horizon will then assume none and flag it.",
                 optional=True)


_GOAL_DEFAULTS = load_assumptions()["goal_defaults"]
_year = TypeAdapter(Annotated[int, PydField(ge=1900, le=2150)])
_term = _field_adapter(Goal, "mortgage_term_years")
_down = _field_adapter(Goal, "down_payment_pct")
_mortgage_rate_pct = TypeAdapter(Annotated[float, PydField(ge=0, le=20)])   # Goal: 0-0.20

# (row id, goal type, name in the profile, label on the form)
GOAL_TYPES = (("house", "house", "House", "Buying a home"),
              ("college", "education", "College", "College"),
              ("car", "car", "Car", "A car"))


def _goal_fields() -> tuple[Field, ...]:
    out = []
    for gid, _, _, label in GOAL_TYPES:
        out += [
            Field(f"{gid}_amount", lambda a, l=label: f"{l}: cost in today's dollars", "money",
                  "Please enter an amount of 0 or more.", _money, help="Enter 0 if none.",
                  group=gid),
            Field(f"{gid}_year", lambda a: "Year", "year",
                  "Please enter the year, like 2030.", _year, group=gid, optional=True),
        ]
        if gid == "house":
            out += [
                Field("house_down_pct", lambda a: "Down payment (%)", "percent",
                      "Please enter a percent between 0 and 100, like 20.", _down,
                      group="house_loan", optional=True,
                      default=_GOAL_DEFAULTS["down_payment_pct"]),
                Field("house_rate", lambda a: "Mortgage rate (%)", "percent",
                      "Please enter a yearly rate between 0 and 20, like 6.5.",
                      _mortgage_rate_pct, group="house_loan", optional=True,
                      default=_GOAL_DEFAULTS["mortgage_rate_pct"]),
                Field("house_term", lambda a: "Mortgage length (years)", "int",
                      "Please enter the loan length in years, like 30.", _term,
                      group="house_loan", optional=True,
                      default=_GOAL_DEFAULTS["mortgage_term_years"]),
            ]
    return tuple(out)


def _debt_fields() -> tuple[Field, ...]:
    out = []
    for t, _, label in DEBT_TYPES:
        out += [
            Field(f"{t}_balance", lambda a, l=label: f"{l}: amount still owed", "money",
                  "Please enter an amount of 0 or more.", _money, help="Enter 0 if none.",
                  group=t),
            Field(f"{t}_payment", lambda a: "Monthly payment", "money",
                  "Please enter a monthly amount of 0 or more.", _money, group=t),
            Field(f"{t}_rate", lambda a: "Interest rate (%)", "percent",
                  "Please enter a yearly rate between 0 and 40, like 6.5.", _rate_pct, group=t),
        ]
    return tuple(out)

MARITAL_OPTIONS = (("single", "Just me"), ("married", "Me and my spouse or partner"))
RISK_OPTIONS = (("conservative", "Sell, to stop further losses"),
                ("balanced", "Hold and wait"),
                ("aggressive", "Buy more while prices are low"))

PAGES: list[Page] = [
    Page("about_you", "About you", (
        Field("m0_name", lambda a: "First name", "text", "Please enter your first name."),
        Field("m0_age", lambda a: "Age", "int", "Please enter an age between 18 and 100.",
              _field_adapter(Member, "age")),
        Field("m0_income", lambda a: "Yearly salary before tax", "money",
              "Please enter a yearly amount of 0 or more.",
              _field_adapter(Member, "annual_income"), help="Enter 0 if you're not working."),
        Field("m0_retirement_age", lambda a: "Age you'd like to retire", "int",
              "Retirement age must be later than your current age and at most 80.",
              _field_adapter(Member, "retirement_age")),
        _ss_field(0),
        Field("marital_status", lambda a: "Who is this plan for?", "choice",
              "Please choose who this plan is for.", options=MARITAL_OPTIONS),
    )),
    Page("partner", "Your partner", (
        Field("m1_name", lambda a: "Their first name", "text",
              "Please enter a first name that's different from yours."),
        Field("m1_age", lambda a: _cap(f"{_partner(a)}'s age"), "int",
              "Please enter an age between 18 and 100.", _field_adapter(Member, "age")),
        Field("m1_income", lambda a: _cap(f"{_partner(a)}'s yearly salary before tax"),
              "money", "Please enter a yearly amount of 0 or more.",
              _field_adapter(Member, "annual_income"), help="Enter 0 if not working."),
        Field("m1_retirement_age", lambda a: f"Age {_partner(a)} would like to retire", "int",
              "Retirement age must be later than their current age and at most 80.",
              _field_adapter(Member, "retirement_age")),
        _ss_field(1),
    ), applies=_married),
    Page("savings", "Savings", (
        Field("cash_savings", lambda a: "Cash (checking and savings combined)", "money",
              "Please enter an amount of 0 or more.", _money),
        Field("brokerage", lambda a: "Regular (taxable) investment account", "money",
              "Please enter an amount of 0 or more.", _money, help="Enter 0 if none."),
        Field("pretax_401k", lambda a: "401(k) or other pre-tax retirement accounts", "money",
              "Please enter an amount of 0 or more.", _money, help="Enter 0 if none."),
        Field("roth", lambda a: "Roth accounts", "money",
              "Please enter an amount of 0 or more.", _money, help="Enter 0 if none."),
    )),
    Page("k401", "401(k) contributions", (
        Field("k401_employee_pct", lambda a: "% of your salary you put into your 401(k)",
              "percent", "Please enter a percent between 0 and 100, like 7.", _pct,
              help="Enter 0 if you don't contribute."),
        Field("k401_match_cap_pct", lambda a: "Your employer matches up to what % of salary?",
              "percent", "Please enter a percent between 0 and 100, like 3.5.", _pct,
              help="Enter 0 if there's no match."),
    ), applies=_has_income),
    Page("spending", "Spending", (
        Field("rent_monthly", lambda a: "Monthly rent", "money",
              "Please enter a monthly amount of 0 or more.", _money,
              help="Enter 0 if you own your home."),
        Field("home_value", lambda a: "Home value, if you own one (optional)", "money",
              "Please enter an amount of 0 or more, or leave it blank.", _money,
              help="Roughly what it would sell for today. Counts in net worth only; "
                   "Horizon never plans to sell it. Leave blank if you rent.",
              optional=True),
        Field("other_expenses", lambda a: "Everything else you spend in a year", "money",
              "Please enter a yearly amount of 0 or more.", _money,
              help="Food, bills, transport, travel, and so on. Leave out loan payments: "
                   "the next question covers them."),
        Field("has_debts", lambda a: "Do you have any loans or debts?", "choice",
              "Please choose Yes or No.", options=YES_NO,
              help="Mortgage, student loans, car loan, credit cards."),
        Field("has_goals", lambda a: "Any big goals coming up?", "choice",
              "Please choose Yes or No.", options=YES_NO,
              help="Buying a home, college, a car. You can add more later in chat."),
    )),
    Page("debts", "Your debts", _debt_fields(), applies=_has_debts),
    Page("goals", "Your goals", _goal_fields(), applies=_has_goals),
    Page("retirement", "Retirement goals", (
        Field("retirement_spending_goal",
              lambda a: "How much would you like to spend each year in retirement?", "money",
              "Please enter a yearly amount greater than 0.",
              _field_adapter(HouseholdProfile, "retirement_spending_goal"),
              help="In today's dollars."),
        Field("risk_tolerance",
              lambda a: "If your investments dropped 25% in a year, what would you do?",
              "choice", "Please choose one option.", options=RISK_OPTIONS),
        Field("surplus_saved_pct",
              lambda a: "Of the money left over each year, what % do you plan to save?",
              "percent", "Please enter a percent between 0 and 100, like 50.",
              _field_adapter(SurplusSaved, "pct")),
    )),
]
PAGE_BY_ID: dict[str, Page] = {p.id: p for p in PAGES}
FIELD_BY_ID: dict[str, Field] = {f.id: f for p in PAGES for f in p.fields}
PAGE_OF_FIELD: dict[str, str] = {f.id: p.id for p in PAGES for f in p.fields}

# For returning customers whose profile already exists: only these can be gaps.
GAP_FIELDS: dict[str, str] = {          # field id -> HouseholdProfile attribute
    "retirement_spending_goal": "retirement_spending_goal",
    "risk_tolerance": "risk_tolerance",
    "has_debts": "debts",               # older profiles: debts were never asked (None)
}
DEBT_FIELD_IDS: list[str] = PAGE_BY_ID["debts"].field_ids


def debt_errors(answers: dict) -> dict[str, str]:
    """Rules across the debts boxes (only once every box has a value)."""
    if not all(fid in answers for fid in DEBT_FIELD_IDS):
        return {}
    errors: dict[str, str] = {}
    for t, _, _ in DEBT_TYPES:
        balance, payment, rate = (answers[f"{t}_balance"], answers[f"{t}_payment"],
                                  answers[f"{t}_rate"])
        interest = balance * rate / 100 / 12
        if balance > 0 and payment <= interest:
            errors[f"{t}_payment"] = (f"The payment must be more than the monthly interest "
                                      f"(${interest:,.0f}), or the loan never gets paid off.")
    if all(answers[f"{t}_balance"] == 0 for t, _, _ in DEBT_TYPES):
        errors[f"{DEBT_TYPES[0][0]}_balance"] = ("Please enter at least one debt, or go back "
                                                 "and answer No.")
    return errors


def goal_errors(answers: dict, current_year: int) -> dict[str, str]:
    """Rules across the goal boxes (only once every required box has a value)."""
    if not all(f"{gid}_amount" in answers for gid, *_ in GOAL_TYPES):
        return {}
    errors: dict[str, str] = {}
    for gid, *_ in GOAL_TYPES:
        if answers[f"{gid}_amount"] > 0:
            year = answers.get(f"{gid}_year")
            if year is None or year <= current_year:
                errors[f"{gid}_year"] = f"Please enter a year after {current_year}."
    if answers.get("house_amount", 0) > 0:
        for fid in ("house_down_pct", "house_rate", "house_term"):
            if answers.get(fid) is None:
                errors[fid] = FIELD_BY_ID[fid].hint
    if all(answers[f"{gid}_amount"] == 0 for gid, *_ in GOAL_TYPES):
        errors["house_amount"] = "Please enter at least one goal, or go back and answer No."
    return errors


def goals_from_answers(answers: dict) -> list[Goal]:
    if answers.get("has_goals") != "yes":
        return []
    goals = []
    for gid, gtype, name, _ in GOAL_TYPES:
        if answers.get(f"{gid}_amount", 0) > 0:
            extra = {}
            if gid == "house":
                extra = {"down_payment_pct": answers["house_down_pct"],
                         "mortgage_rate": answers["house_rate"] / 100,
                         "mortgage_term_years": answers["house_term"]}
            goals.append(Goal(name=name, type=gtype, target_year=answers[f"{gid}_year"],
                              amount=answers[f"{gid}_amount"], **extra))
    return goals


def debts_from_answers(answers: dict) -> list[Debt]:
    """'No' -> []; 'Yes' -> one Debt per type with a balance above $0."""
    if answers.get("has_debts") != "yes":
        return []
    return [Debt(name=name, type=t, balance=answers[f"{t}_balance"],
                 rate=answers[f"{t}_rate"] / 100, monthly_payment=answers[f"{t}_payment"])
            for t, name, _ in DEBT_TYPES if answers[f"{t}_balance"] > 0]


def cross_field_errors(answers: dict) -> dict[str, str]:
    """Rules that involve more than one answer. Returns {field_id: message}."""
    errors: dict[str, str] = {}
    for i in (0, 1):
        keys = [f"m{i}_name", f"m{i}_age", f"m{i}_income", f"m{i}_retirement_age"]
        if all(k in answers for k in keys):
            try:
                Member(name=answers[keys[0]], age=answers[keys[1]],
                       annual_income=answers[keys[2]], retirement_age=answers[keys[3]])
            except ValidationError:
                errors[keys[3]] = FIELD_BY_ID[keys[3]].hint
    if "m1_name" in answers and str(answers["m1_name"]).lower() == str(answers.get("m0_name", "")).lower():
        errors["m1_name"] = FIELD_BY_ID["m1_name"].hint
    if _has_debts(answers):
        errors.update(debt_errors(answers))
    if _has_goals(answers):
        errors.update(goal_errors(answers, datetime.now(timezone.utc).year))
    return errors


def applicable_pages(answers: dict) -> list[Page]:
    return [p for p in PAGES if p.applies(answers)]


def prune(answers: dict) -> dict:
    """Drop answers from pages that no longer apply (e.g. married -> single)."""
    keep = {fid for p in applicable_pages(answers) for fid in p.field_ids}
    return {k: v for k, v in answers.items() if k in keep}


def build_profile(answers: dict, current_year: int) -> HouseholdProfile:
    """Complete answers -> validated HouseholdProfile (raises ValidationError if not)."""
    cash_rate = float(load_assumptions()["returns"]["cash_default"])
    def ss(i: int):          # asked per month (as ssa.gov shows it), stored per year
        monthly = answers.get(f"m{i}_ss_monthly")
        return monthly * 12 if monthly is not None else None

    members = [Member(name=answers["m0_name"], age=answers["m0_age"],
                      annual_income=answers["m0_income"],
                      retirement_age=answers["m0_retirement_age"], ss_estimate=ss(0))]
    if answers["marital_status"] == "married":
        members.append(Member(name=answers["m1_name"], age=answers["m1_age"],
                              annual_income=answers["m1_income"],
                              retirement_age=answers["m1_retirement_age"], ss_estimate=ss(1)))
    owner = members[0].name

    # Simplification: all accounts start under the first member; details can be
    # edited later through profile updates.
    accounts = [
        Account(name="Cash savings", type="cash", owner=owner,
                balance=answers["cash_savings"], rate=cash_rate),
        Account(name="Brokerage", type="non_qualified", owner=owner, balance=answers["brokerage"]),
    ]
    contributing = (answers.get("k401_employee_pct") or 0) > 0
    if answers["pretax_401k"] > 0 or contributing:
        accounts.append(Account(name="401(k)", type="qualified", owner=owner,
                                balance=answers["pretax_401k"]))
    if answers["roth"] > 0:
        accounts.append(Account(name="Roth", type="roth", owner=owner, balance=answers["roth"]))

    contributions = []
    if contributing:
        cap = answers.get("k401_match_cap_pct") or 0.0
        contributions.append(Contribution(
            account="401(k)", employee_pct=answers["k401_employee_pct"],
            employer_match_pct=100.0 if cap > 0 else 0.0, employer_match_cap_pct=cap))

    expenses = []
    if answers["rent_monthly"] > 0:
        expenses.append(Expense(name="Rent", yearly_amount=answers["rent_monthly"] * 12,
                                start_year=current_year))
    if answers["other_expenses"] > 0:
        expenses.append(Expense(name="Living expenses", yearly_amount=answers["other_expenses"],
                                start_year=current_year))

    return HouseholdProfile(
        members=members,
        marital_status=answers["marital_status"],
        accounts=accounts,
        contributions=contributions,
        expenses=expenses,
        retirement_spending_goal=answers["retirement_spending_goal"],
        risk_tolerance=answers["risk_tolerance"],
        surplus_saved=SurplusSaved(pct=answers["surplus_saved_pct"], account="Brokerage"),
        debts=debts_from_answers(answers),
        goals=goals_from_answers(answers),
        home_value=answers.get("home_value") or None,
    )
