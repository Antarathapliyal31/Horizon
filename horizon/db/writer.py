"""
horizon/db/writer.py — server-side persistence via the horizon_writer Postgres role.

NOT an LLM tool. Never register with the advisor agent.
The LLM may only propose profile changes; app code validates them, the user
confirms in the UI, then app code calls save_profile() (or the other writer
functions) with user_id taken from the authenticated session — never from
chat text or LLM output.

Permissions per table (migration 20261203000001_initial_schema.sql):

  households      INSERT, UPDATE; column-level SELECT on user_id only.
                  No DELETE, no SELECT on profile.
  profile_changes INSERT only. Append-only; rows are immutable once written.
  audit_log       INSERT only. Append-only; rows are immutable once written.
  messages        INSERT only. Append-only; rows are immutable once written.
"""
from __future__ import annotations

import json
import os
import uuid as _uuid_mod
from typing import TypedDict

import psycopg
from dotenv import load_dotenv

from models.profile import HouseholdProfile

load_dotenv()

_VALID_SOURCES: frozenset[str] = frozenset({"intake", "chat"})
_VALID_ROLES: frozenset[str] = frozenset({"user", "assistant"})


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _dsn() -> str:
    return os.environ["HORIZON_WRITER_DSN"]


def _validate_user_id(user_id: str) -> None:
    try:
        _uuid_mod.UUID(user_id)
    except (ValueError, AttributeError):
        raise ValueError(f"user_id is not a valid UUID: {user_id!r}")


def _validate_source(source: str) -> None:
    if source not in _VALID_SOURCES:
        raise ValueError(
            f"source must be one of {sorted(_VALID_SOURCES)}, got {source!r}"
        )


# ---------------------------------------------------------------------------
# TypedDicts
# ---------------------------------------------------------------------------

class ProfileChangeInput(TypedDict, total=False):
    field: str
    old_value: str | None
    new_value: str


class AuditLogInput(TypedDict, total=False):
    thread_id: str | None
    question: str | None
    guardrail_result: str | None
    tools_called: list | None          # serialized to JSONB
    compliance_decision: str | None
    compliance_feedback: str | None
    retries: int
    final_answer: str | None
    seed: int | None
    assumptions_version: str | None
    model: str | None
    langfuse_trace_id: str | None


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def _save_household_json(user_id: str, profile_json: str,
                         changes: list[ProfileChangeInput], source: str) -> None:
    """
    Write households.profile and append profile_change rows in ONE transaction.

    Uses UPDATE-then-INSERT instead of an upsert: ON CONFLICT DO UPDATE needs
    SELECT on the profile column, which horizon_writer deliberately lacks.
    """
    with psycopg.connect(_dsn()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                update public.households
                   set profile = %s::jsonb,
                       updated_at = now()
                 where user_id = %s
                """,
                (profile_json, user_id),
            )
            if cur.rowcount == 0:
                cur.execute(
                    """
                    insert into public.households (id, user_id, profile)
                    values (%s, %s, %s::jsonb)
                    """,
                    (str(_uuid_mod.uuid4()), user_id, profile_json),
                )

            if changes:
                cur.executemany(
                    """
                    insert into public.profile_changes
                        (id, user_id, source, field, old_value, new_value)
                    values (%s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            str(_uuid_mod.uuid4()),
                            user_id,
                            source,
                            c["field"],
                            str(c["old_value"]) if c.get("old_value") is not None else None,
                            str(c["new_value"]),
                        )
                        for c in changes
                    ],
                )
        # Commits on clean exit; rolls back on any exception.


def save_profile(
    user_id: str,
    profile: HouseholdProfile,
    changes: list[ProfileChangeInput],
    source: str,
) -> None:
    """Save a complete, validated HouseholdProfile (plus its change rows)."""
    _validate_user_id(user_id)
    _validate_source(source)
    if not isinstance(profile, HouseholdProfile):
        raise TypeError("profile must be a validated HouseholdProfile instance")
    _save_household_json(user_id, profile.model_dump_json(), changes, source)


def save_draft(
    user_id: str,
    draft: "IntakeDraft",
    changes: list[ProfileChangeInput],
    source: str = "intake",
) -> None:
    """
    Save a half-finished intake so the user can resume later.
    Only accepts a validated IntakeDraft (every answer re-checked by Pydantic).
    Stored as {"draft": {"answers": {...}}} in households.profile.
    """
    from horizon.intake.draft import IntakeDraft   # local import avoids a cycle

    _validate_user_id(user_id)
    _validate_source(source)
    if not isinstance(draft, IntakeDraft):
        raise TypeError("draft must be a validated IntakeDraft instance")
    _save_household_json(user_id, json.dumps(draft.to_stored_json()), changes, source)


def write_audit_log(user_id: str, entry: AuditLogInput) -> str:
    """
    Insert one audit_log row. Returns the new row's id as a UUID string.
    The id is generated in Python (uuid4) and passed in the INSERT so that
    no RETURNING clause — and therefore no SELECT privilege — is needed.
    tools_called is accepted as a Python list/dict and serialized to JSONB.
    """
    _validate_user_id(user_id)
    row_id = str(_uuid_mod.uuid4())

    tools_json = (
        json.dumps(entry.get("tools_called"))
        if entry.get("tools_called") is not None
        else None
    )

    with psycopg.connect(_dsn()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                insert into public.audit_log (
                    id, user_id, thread_id, question, guardrail_result,
                    tools_called, compliance_decision, compliance_feedback,
                    retries, final_answer, seed, assumptions_version,
                    model, langfuse_trace_id
                )
                values (
                    %s::uuid, %s, %s, %s, %s,
                    %s::jsonb, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s
                )
                """,
                (
                    row_id,
                    user_id,
                    entry.get("thread_id"),
                    entry.get("question"),
                    entry.get("guardrail_result"),
                    tools_json,
                    entry.get("compliance_decision"),
                    entry.get("compliance_feedback"),
                    entry.get("retries", 0),
                    entry.get("final_answer"),
                    entry.get("seed"),
                    entry.get("assumptions_version"),
                    entry.get("model"),
                    entry.get("langfuse_trace_id"),
                ),
            )
        # commit on exit
    return row_id


def write_message(
    user_id: str,
    thread_id: str,
    role: str,
    content: str,
) -> str:
    """
    Insert one messages row. Returns the new row's id as a UUID string.
    The id is generated in Python (uuid4) so no RETURNING / SELECT is needed.
    role must be 'user' or 'assistant'.
    """
    _validate_user_id(user_id)
    if role not in _VALID_ROLES:
        raise ValueError(
            f"role must be one of {sorted(_VALID_ROLES)}, got {role!r}"
        )
    if not thread_id:
        raise ValueError("thread_id must not be empty")
    if not content:
        raise ValueError("content must not be empty")

    row_id = str(_uuid_mod.uuid4())

    with psycopg.connect(_dsn()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                insert into public.messages (id, user_id, thread_id, role, content)
                values (%s::uuid, %s, %s, %s, %s)
                """,
                (row_id, user_id, thread_id, role, content),
            )
        # commit on exit
    return row_id
