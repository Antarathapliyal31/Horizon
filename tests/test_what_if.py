"""Step 9: the what_if tool, the three standard levers and the override checks (no LLM)."""
from __future__ import annotations

import pytest

from agent.overrides import check_overrides
from tests.test_finance_tools import _family
from tools.monte_carlo import monte_carlo
from tools.what_if import WhatIfOverrides, standard_levers, what_if


def test_what_if_spending_before_and_after():
    p = _family()
    r = what_if(p, WhatIfOverrides(retirement_spending=55000))
    assert r["changes"] == [{"name": "Retirement spending (today's dollars)",
                             "from": 60000.0, "to": 55000.0}]
    assert r["before"]["success_rate"] == monte_carlo(p)["success_rate"]
    assert r["after"]["success_rate"] > r["before"]["success_rate"]     # spend less, safer


def test_what_if_never_changes_the_saved_profile():
    p = _family()
    before = p.model_dump()
    what_if(p, WhatIfOverrides(retirement_age=62, retirement_age_member="Sam", stocks_pct=50))
    assert p.model_dump() == before


def test_what_if_member_and_mix_and_inflation():
    r = what_if(_family(), WhatIfOverrides(ss_claim_age=70, ss_claim_age_member="Riya",
                                           stocks_pct=50, inflation_pct=2.5))
    names = [c["name"] for c in r["changes"]]
    assert names == ["Riya's Social Security claim age", "Stocks in invested accounts (%)",
                     "Inflation (%)"]


def test_what_if_is_deterministic():
    o = WhatIfOverrides(retirement_spending=55000)
    assert what_if(_family(), o) == what_if(_family(), o)


def test_standard_levers_are_computed_in_code():
    levers = standard_levers(_family())
    assert [l["id"] for l in levers] == ["spend_less", "retire_later", "claim_ss_at_70"]
    assert "$54,000" in levers[0]["label"]                     # 10% of 60,000, by code
    assert "Sam at 62 and Riya at 57" in levers[1]["label"]
    for l in levers:
        assert l["change_points"] == round((l["success_rate_after"] - l["success_rate_before"]) * 100, 1)


def test_levers_skip_what_doesnt_apply():
    p = _family()
    data = p.model_dump()
    for m in data["members"]:
        m["ss_claim_age"] = 70
    from models.profile import HouseholdProfile
    ids = [l["id"] for l in standard_levers(HouseholdProfile.model_validate(data))]
    assert "claim_ss_at_70" not in ids


# ---------------------------------------------------------------------------
# Override checks (rule 3)
# ---------------------------------------------------------------------------

def test_override_must_be_in_the_users_message():
    o, notes = check_overrides({"retirement_spending": 55000}, "what if we spend 55k instead?",
                               _family())
    assert o.retirement_spending == 55000 and notes == []


def test_number_the_llm_calculated_is_dropped():
    o, notes = check_overrides({"retirement_age": 62}, "what if we retire 2 years later?", _family())
    assert o is None
    assert "exact number" in notes[0]


def test_out_of_range_and_unknown_member_are_dropped():
    o, notes = check_overrides({"retirement_age": 95}, "retire at 95", _family())
    assert o is None and "outside the range" in notes[0]
    o, notes = check_overrides({"retirement_age": 62, "retirement_age_member": "Alex"},
                               "what if Alex retires at 62", _family())
    assert o is None and "Alex" in notes[0]


def test_override_that_breaks_profile_rules_is_rejected():
    # Riya is 30: retiring at 25 isn't after her current age
    o, notes = check_overrides({"retirement_age": 25, "retirement_age_member": "Riya"},
                               "what if Riya retires at 25", _family())
    assert o is None and "don't fit" in notes[0]


def test_member_names_are_matched_case_insensitively():
    o, _ = check_overrides({"ss_claim_age": 70, "ss_claim_age_member": "riya"},
                           "what if riya claims at 70", _family())
    assert o.ss_claim_age_member == "Riya"
