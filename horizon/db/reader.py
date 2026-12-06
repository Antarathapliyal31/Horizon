"""
horizon/db/reader.py — reads, always as the logged-in user.

Uses the Supabase client created with the PUBLISHABLE key and signed in as the
user, so row-level security limits every read to that user's own rows.
Never pass a user_id that came from chat text or the LLM (rule 4).
"""
from __future__ import annotations


def load_household_json(client, user_id: str) -> dict:
    """The stored profile JSON for this user, or {} for a new customer."""
    resp = (client.table("households")
            .select("profile")
            .eq("user_id", user_id)
            .limit(1)
            .execute())
    if not resp.data:
        return {}
    return resp.data[0].get("profile") or {}


def load_recent_messages(client, user_id: str, thread_id: str, limit: int = 20) -> list[dict]:
    """Recent chat history for one thread, oldest first (for graph state)."""
    resp = (client.table("messages")
            .select("role, content, created_at")
            .eq("user_id", user_id)
            .eq("thread_id", thread_id)
            .order("created_at", desc=True)
            .limit(limit)
            .execute())
    return list(reversed(resp.data or []))


def load_profile_changes(client, user_id: str, limit: int = 20) -> list[dict]:
    """The latest profile changes (wizard and chat), newest first. RLS: own rows only."""
    resp = (client.table("profile_changes")
            .select("created_at, source, field, old_value, new_value")
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .limit(limit)
            .execute())
    return list(resp.data or [])
