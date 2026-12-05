"""
Live end-to-end check of one chat turn (step 11): real Sonnet + Haiku, real Supabase
(TEST USER 2) through RLS and the horizon_writer role, and real Langfuse if its keys
are set. Skipped when the env vars are missing. Makes ~5 API calls.

It checks that after one turn:
  - the masked question and the answer are in `messages`,
  - exactly one `audit_log` row exists for the turn, readable by the user through RLS,
  - that row links to the Langfuse trace.

Run: pytest tests/test_turn_live.py -v -s
"""
from __future__ import annotations

import json
import os
import uuid

import pytest
from dotenv import load_dotenv

load_dotenv()

_REQUIRED = ["ANTHROPIC_API_KEY", "SUPABASE_URL", "SUPABASE_PUBLISHABLE_KEY",
             "TEST_USER2_EMAIL", "TEST_USER2_PASSWORD", "HORIZON_WRITER_DSN"]
pytestmark = pytest.mark.skipif(any(not os.getenv(v) for v in _REQUIRED),
                                reason="live turn test skipped: env vars not set")


@pytest.fixture(scope="module")
def user2():
    from supabase import create_client
    client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_PUBLISHABLE_KEY"])
    res = client.auth.sign_in_with_password({"email": os.environ["TEST_USER2_EMAIL"],
                                             "password": os.environ["TEST_USER2_PASSWORD"]})
    yield client, res.user.id          # user_id from the session, never from text
    client.auth.sign_out()


def test_one_turn_writes_messages_and_one_audit_row(user2):
    from agent.graph import real_deps, run_turn
    from horizon.db import writer
    from tests.test_finance_tools import _k401_household

    client, uid = user2
    writer.save_profile(uid, _k401_household(risk_tolerance="balanced"),
                        [{"field": "test_setup", "old_value": None, "new_value": "live turn"}],
                        source="intake")
    thread = f"live-{uuid.uuid4()}"
    deps = real_deps(client, current_year=2026)
    out = run_turn(deps, uid, thread,
                   "My account number is 12345678901. What's my net worth right now?")
    deps.tracer.flush()
    print(f"\nroute: {out['route']}\ncompliance: {out['compliance']}\n{out['answer']}")
    if out["trace_id"]:
        print("Langfuse trace:", deps.tracer.client.get_trace_url(trace_id=out["trace_id"]))

    assert out["error"] is None and out["audit_error"] is None and out["save_error"] is None

    msgs = (client.table("messages").select("role, content").eq("thread_id", thread)
            .order("created_at").execute().data)
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert "12345678901" not in msgs[0]["content"] and "<US_BANK_NUMBER>" in msgs[0]["content"]

    rows = client.table("audit_log").select("*").eq("thread_id", thread).execute().data
    assert len(rows) == 1
    row = rows[0]
    assert "12345678901" not in json.dumps(row)
    assert row["final_answer"] == out["answer"]
    assert "balance_sheet" in [t["name"] for t in row["tools_called"]]
    assert row["compliance_decision"] == "pass"
    assert row["seed"] == 42 and len(row["assumptions_version"]) == 12
    assert row["langfuse_trace_id"] == out["trace_id"]
