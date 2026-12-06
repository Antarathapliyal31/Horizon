"""
horizon/ui/services.py — everything the screens need from the outside world, in one place.

The real version talks to Supabase (auth + reads with the user's session, so RLS
applies), the writer role, Anthropic and Langfuse. Tests put a fake Services object
in st.session_state["services"] before the app runs, so the screens can be tested
without any network.

Rule 4: user_id always comes from the Supabase auth session returned by sign_in /
sign_up, never from anything the user typed.
"""
from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional


class AuthError(Exception):
    """A user-facing sign-in / sign-up problem (wrong password, confirm email, ...)."""


@dataclass
class Services:
    sign_in: Callable[[str, str], str]                  # -> user_id from the auth session
    sign_up: Callable[[str, str], str]                  # -> user_id, or AuthError
    sign_out: Callable[[], None]
    intake: Callable[[str], Any]                        # user_id -> IntakeService
    run_turn: Callable[..., dict]                       # user_id, thread_id, message, on_step=
    load_history: Callable[[str, str], list[dict]]      # user_id, thread_id
    latest_thread: Callable[[str], Optional[str]]       # user_id -> last thread id
    apply_update: Callable[[str, Any], None]            # user_id, Proposal (after Confirm)
    trace_url: Callable[[Optional[str]], Optional[str]]
    current_year: int
    load_changes: Callable[[str], list[dict]] = lambda uid: []   # user_id -> recent changes


def new_thread_id() -> str:
    return str(uuid.uuid4())


def real_services() -> Services:
    from supabase import create_client

    from agent.graph import real_deps, run_turn
    from horizon.db import writer
    from horizon.db.reader import load_profile_changes, load_recent_messages
    from horizon.intake.service import IntakeService
    from horizon.intake.updates import apply_update

    client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_PUBLISHABLE_KEY"])
    year = datetime.now(timezone.utc).year
    deps_holder: dict = {}

    def deps():
        if "deps" not in deps_holder:
            deps_holder["deps"] = real_deps(client, current_year=year)
        return deps_holder["deps"]

    def sign_in(email: str, password: str) -> str:
        try:
            res = client.auth.sign_in_with_password({"email": email, "password": password})
        except Exception as e:
            raise AuthError("Wrong email or password.") from e
        return res.user.id

    def sign_up(email: str, password: str) -> str:
        try:
            res = client.auth.sign_up({"email": email, "password": password})
        except Exception as e:
            raise AuthError(f"Couldn't create the account: {e}") from e
        if res.session is None:      # Supabase "Confirm email" is on
            raise AuthError("Account created. Check your email to confirm it, then log in.")
        return res.user.id

    def latest_thread(user_id: str) -> Optional[str]:
        rows = (client.table("messages").select("thread_id").eq("user_id", user_id)
                .order("created_at", desc=True).limit(1).execute().data)
        return rows[0]["thread_id"] if rows else None

    def trace_url(trace_id: Optional[str]) -> Optional[str]:
        tracer = deps().tracer
        if not trace_id or not getattr(tracer, "enabled", False):
            return None
        try:
            return tracer.client.get_trace_url(trace_id=trace_id)
        except Exception:
            return None

    return Services(
        sign_in=sign_in,
        sign_up=sign_up,
        sign_out=lambda: client.auth.sign_out(),
        intake=lambda uid: IntakeService(client, uid, current_year=year),
        run_turn=lambda uid, tid, msg, on_step=None: run_turn(deps(), uid, tid, msg,
                                                              on_step=on_step),
        load_history=lambda uid, tid: load_recent_messages(client, uid, tid, limit=50),
        latest_thread=latest_thread,
        apply_update=lambda uid, proposal: apply_update(uid, proposal, writer.save_profile,
                                                        audit_fn=writer.write_audit_log),
        trace_url=trace_url,
        current_year=year,
        load_changes=lambda uid: load_profile_changes(client, uid, limit=20),
    )
