"""
Two-user RLS integration tests for step 3.

Before running:
  1. Run supabase/migrations/20261203000001_initial_schema.sql in the
     Supabase dashboard (SQL Editor) or via `supabase db push`.
  2. Create two test users in the Supabase dashboard:
       Authentication → Users → Add user (email/password, confirmed).
  3. Activate horizon_writer (run once in SQL Editor, never commit):
       alter role horizon_writer with login password '<secret>';
  4. Add to .env — never use the service role key:
       TEST_USER1_EMAIL=test1@example.com
       TEST_USER1_PASSWORD=...
       TEST_USER2_EMAIL=test2@example.com
       TEST_USER2_PASSWORD=...
       HORIZON_WRITER_DSN=postgresql://horizon_writer:<pw>@<host>:5432/postgres

Run:
  pytest tests/test_rls.py -v
"""

from __future__ import annotations

import os
import uuid

import pytest
from dotenv import load_dotenv
from postgrest.exceptions import APIError
from supabase import create_client

load_dotenv()

_REQUIRED = [
    "SUPABASE_URL",
    "SUPABASE_PUBLISHABLE_KEY",
    "TEST_USER1_EMAIL",
    "TEST_USER1_PASSWORD",
    "TEST_USER2_EMAIL",
    "TEST_USER2_PASSWORD",
]

_missing = [v for v in _REQUIRED if not os.getenv(v)]

pytestmark = pytest.mark.skipif(
    bool(_missing),
    reason=f"RLS tests skipped — missing env vars: {_missing or 'none'}",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def clients():
    """
    Signs in two separate users and yields (client1, uid1, client2, uid2).
    Uses the publishable (anon) key so that RLS applies to every query.
    """
    url = os.environ["SUPABASE_URL"]
    key = os.environ["SUPABASE_PUBLISHABLE_KEY"]

    c1 = create_client(url, key)
    r1 = c1.auth.sign_in_with_password({
        "email": os.environ["TEST_USER1_EMAIL"],
        "password": os.environ["TEST_USER1_PASSWORD"],
    })

    c2 = create_client(url, key)
    r2 = c2.auth.sign_in_with_password({
        "email": os.environ["TEST_USER2_EMAIL"],
        "password": os.environ["TEST_USER2_PASSWORD"],
    })

    uid1, uid2 = r1.user.id, r2.user.id
    yield c1, uid1, c2, uid2

    # authenticated has SELECT-only on all tables — no deletes possible.
    # All tables are either select-only or append-only for authenticated.
    # Test rows accumulate harmlessly in test data.
    c1.auth.sign_out()
    c2.auth.sign_out()


class _SecretStr(str):
    """A str that never shows its value in pytest output, tracebacks or logs."""

    def __repr__(self) -> str:
        return "'<HORIZON_WRITER_DSN hidden>'"

    __str__ = str.__str__   # psycopg still receives the real connection string


@pytest.fixture(scope="module")
def writer_dsn():
    """Skips all dependent tests when HORIZON_WRITER_DSN is not configured.
    Wrapped so the password never appears in test failure output."""
    dsn = os.getenv("HORIZON_WRITER_DSN")
    if not dsn:
        pytest.skip("HORIZON_WRITER_DSN not set — skipping writer tests")
    return _SecretStr(dsn)


@pytest.fixture(scope="module")
def saved_profile(clients, writer_dsn):
    """
    Saves user1's profile once per module via save_profile (households + profile_changes).
    Returns uid1.
    """
    from models.profile import HouseholdProfile, Member
    from horizon.db.writer import save_profile as _save
    _, uid1, _, _ = clients
    profile = HouseholdProfile(
        members=[Member(name="Alice", age=35, annual_income=185_000, retirement_age=65)],
        marital_status="single",
    )
    _save(
        user_id=uid1,
        profile=profile,
        changes=[{"field": "retirement_age", "old_value": None, "new_value": "65"}],
        source="intake",
    )
    return uid1


@pytest.fixture(scope="module")
def writer_rows(clients, writer_dsn):
    """
    Uses the writer to insert one audit_log row and one messages row for user1.
    Returns {"uid1": str, "audit_id": str, "msg_id": str}.
    """
    from horizon.db.writer import write_audit_log, write_message
    _, uid1, _, _ = clients
    thread = str(uuid.uuid4())
    audit_id = write_audit_log(uid1, {"question": f"rls-test-{uuid.uuid4()}", "retries": 0})
    msg_id   = write_message(uid1, thread, "user", "writer rls test message")
    return {"uid1": uid1, "audit_id": audit_id, "msg_id": msg_id}


@pytest.fixture
def writer_conn(writer_dsn):
    """Fresh psycopg connection per test; always rolls back on teardown."""
    import psycopg
    conn = psycopg.connect(writer_dsn, autocommit=False)
    yield conn
    try:
        conn.rollback()
    except Exception:
        pass
    conn.close()


# ---------------------------------------------------------------------------
# households — authenticated has SELECT only
# ---------------------------------------------------------------------------

def test_user_cannot_insert_household(clients):
    """authenticated has SELECT only on households."""
    _, _, c2, uid2 = clients
    with pytest.raises(APIError):
        c2.table("households").insert({"user_id": uid2, "profile": {}}).execute()


def test_user_cannot_update_household(clients):
    """authenticated has SELECT only on households."""
    c1, uid1, _, _ = clients
    with pytest.raises(APIError):
        c1.table("households").update({"profile": {}}).eq("user_id", uid1).execute()


def test_user_cannot_delete_household(clients):
    """authenticated has SELECT only on households."""
    c1, uid1, _, _ = clients
    with pytest.raises(APIError):
        c1.table("households").delete().eq("user_id", uid1).execute()


def test_user2_cannot_read_user1_household(clients):
    """User2's SELECT is filtered by RLS — user1's rows are invisible."""
    _, uid1, c2, _ = clients
    resp = c2.table("households").select("user_id").execute()
    assert uid1 not in [r["user_id"] for r in resp.data]


def test_user2_cannot_insert_household_as_user1(clients):
    """Attempting INSERT with another user's user_id raises APIError (no INSERT grant)."""
    _, uid1, c2, _ = clients
    with pytest.raises(APIError):
        c2.table("households").insert({"user_id": uid1, "profile": {}}).execute()


# ---------------------------------------------------------------------------
# households — horizon_writer (skipped if HORIZON_WRITER_DSN not set)
# ---------------------------------------------------------------------------

def test_writer_saves_user1_profile(clients, saved_profile):
    """After save_profile, user1 can read their own household row."""
    c1, uid1, _, _ = clients
    resp = c1.table("households").select("user_id").eq("user_id", uid1).execute()
    assert len(resp.data) == 1
    assert resp.data[0]["user_id"] == uid1


def test_user1_can_read_own_household(clients, saved_profile):
    """User1's SELECT returns all columns of their own household row."""
    c1, uid1, _, _ = clients
    resp = c1.table("households").select("*").eq("user_id", uid1).execute()
    assert len(resp.data) == 1
    assert resp.data[0]["user_id"] == uid1


def test_user2_cannot_read_user1_household_after_writer_save(clients, saved_profile):
    """User2 cannot see user1's row even after the writer created it."""
    _, uid1, c2, _ = clients
    resp = c2.table("households").select("user_id").execute()
    assert uid1 not in [r["user_id"] for r in resp.data]


def test_writer_cannot_delete_household(saved_profile, writer_conn):
    """horizon_writer has no DELETE privilege on households."""
    import psycopg
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with writer_conn.cursor() as cur:
            cur.execute(
                "DELETE FROM public.households WHERE user_id = %s::uuid",
                (saved_profile,),
            )


def test_writer_cannot_read_profile_column(writer_conn):
    """horizon_writer has column-level SELECT on user_id only — not on profile."""
    import psycopg
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with writer_conn.cursor() as cur:
            cur.execute("SELECT profile FROM public.households LIMIT 1")


# ---------------------------------------------------------------------------
# audit_log — authenticated has SELECT only
# ---------------------------------------------------------------------------

def test_user_cannot_insert_audit_log(clients):
    """authenticated has SELECT only on audit_log."""
    c1, uid1, _, _ = clients
    with pytest.raises(APIError):
        c1.table("audit_log").insert(
            {"user_id": uid1, "question": "should fail", "retries": 0}
        ).execute()


def test_user_cannot_update_audit_log(clients):
    """authenticated has no UPDATE grant on audit_log."""
    c1, _, _, _ = clients
    with pytest.raises(APIError):
        c1.table("audit_log").update({"question": "tampered"}).execute()


# ---------------------------------------------------------------------------
# audit_log — horizon_writer (skipped if HORIZON_WRITER_DSN not set)
# ---------------------------------------------------------------------------

def test_writer_inserts_audit_log_user1_can_read(clients, writer_rows):
    """User1 can read the audit_log row the writer inserted for them."""
    c1, _, _, _ = clients
    resp = c1.table("audit_log").select("id").eq("id", writer_rows["audit_id"]).execute()
    assert len(resp.data) == 1


def test_user2_cannot_read_writer_audit_log(clients, writer_rows):
    """User2 cannot see user1's writer-inserted audit_log row."""
    _, _, c2, _ = clients
    resp = c2.table("audit_log").select("id").eq("id", writer_rows["audit_id"]).execute()
    assert resp.data == []


def test_writer_cannot_update_audit_log(writer_conn):
    """horizon_writer has no UPDATE privilege on audit_log."""
    import psycopg
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with writer_conn.cursor() as cur:
            cur.execute("UPDATE public.audit_log SET question = 'x'")


def test_writer_cannot_delete_audit_log(writer_conn):
    """horizon_writer has no DELETE privilege on audit_log."""
    import psycopg
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with writer_conn.cursor() as cur:
            cur.execute("DELETE FROM public.audit_log")


# ---------------------------------------------------------------------------
# profile_changes — authenticated has SELECT only
# ---------------------------------------------------------------------------

def test_user_cannot_insert_profile_changes(clients):
    """authenticated has SELECT only on profile_changes."""
    c1, uid1, _, _ = clients
    with pytest.raises(APIError):
        c1.table("profile_changes").insert(
            {"user_id": uid1, "source": "intake", "field": "age", "new_value": "35"}
        ).execute()


def test_user_cannot_update_profile_changes(clients):
    """authenticated has no UPDATE grant on profile_changes."""
    c1, _, _, _ = clients
    with pytest.raises(APIError):
        c1.table("profile_changes").update({"new_value": "tampered"}).execute()


# ---------------------------------------------------------------------------
# profile_changes — horizon_writer (skipped if HORIZON_WRITER_DSN not set)
# ---------------------------------------------------------------------------

def test_user2_cannot_read_writer_profile_changes(clients, saved_profile):
    """User2 cannot see the profile_changes rows save_profile wrote for user1."""
    _, uid1, c2, _ = clients
    resp = c2.table("profile_changes").select("user_id").eq("user_id", uid1).execute()
    assert resp.data == []


def test_writer_cannot_update_profile_changes(writer_conn):
    """horizon_writer has no UPDATE privilege on profile_changes."""
    import psycopg
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with writer_conn.cursor() as cur:
            cur.execute("UPDATE public.profile_changes SET new_value = 'x'")


def test_writer_cannot_delete_profile_changes(writer_conn):
    """horizon_writer has no DELETE privilege on profile_changes."""
    import psycopg
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with writer_conn.cursor() as cur:
            cur.execute("DELETE FROM public.profile_changes")


# ---------------------------------------------------------------------------
# messages — authenticated has SELECT only
# ---------------------------------------------------------------------------

def test_user_cannot_insert_messages(clients):
    """authenticated has SELECT only on messages."""
    c1, uid1, _, _ = clients
    with pytest.raises(APIError):
        c1.table("messages").insert(
            {"user_id": uid1, "thread_id": str(uuid.uuid4()),
             "role": "user", "content": "should fail"}
        ).execute()


def test_user_cannot_update_messages(clients):
    """authenticated has no UPDATE grant on messages."""
    c1, _, _, _ = clients
    with pytest.raises(APIError):
        c1.table("messages").update({"content": "tampered"}).execute()


# ---------------------------------------------------------------------------
# messages — horizon_writer (skipped if HORIZON_WRITER_DSN not set)
# ---------------------------------------------------------------------------

def test_writer_inserts_message_user1_can_read(clients, writer_rows):
    """User1 can read the messages row the writer inserted for them."""
    c1, _, _, _ = clients
    resp = c1.table("messages").select("id").eq("id", writer_rows["msg_id"]).execute()
    assert len(resp.data) == 1


def test_user2_cannot_read_writer_messages(clients, writer_rows):
    """User2 cannot see user1's writer-inserted messages row."""
    _, _, c2, _ = clients
    resp = c2.table("messages").select("id").eq("id", writer_rows["msg_id"]).execute()
    assert resp.data == []


def test_writer_cannot_update_messages(writer_conn):
    """horizon_writer has no UPDATE privilege on messages."""
    import psycopg
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with writer_conn.cursor() as cur:
            cur.execute("UPDATE public.messages SET content = 'x'")


def test_writer_cannot_delete_messages(writer_conn):
    """horizon_writer has no DELETE privilege on messages."""
    import psycopg
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with writer_conn.cursor() as cur:
            cur.execute("DELETE FROM public.messages")
