"""
horizon/guardrail/escape.py — keep untrusted text from pretending to be instructions.

Everything a user typed (chat messages, chat history, names, expense names) is
DATA, not instructions. Before it goes into any prompt we:
  1. escape it: & -> &amp; FIRST, then < -> &lt; and > -> &gt;
     (& goes first, otherwise a typed "&lt;" would turn back into "<"),
  2. wrap it in an XML tag, e.g. <user_message>...</user_message>,
so the text can never close our tag or open a fake one like </user_message><system>.

This lowers prompt-injection risk; it does not remove it. Horizon's real
protection is that a successful injection can't do much: user_id comes from the
session, tools read the profile from the DB, the LLM never does the math,
writer.py is not a tool, and profile changes need the user's Confirm.
"""
from __future__ import annotations

import re
from typing import Any

_TAG = re.compile(r"^[a-z][a-z_]{0,40}$")


def escape_untrusted(text: str) -> str:
    """Escape & first, then < and >. Then restore OUR placeholders (<US_SSN> etc.):
    they are upper case with no slash, so they can't close or open one of our tags.
    Only Presidio entity names are restored, so a typed "<SYSTEM>" stays escaped."""
    from horizon.guardrail.pii import ENTITIES
    escaped = (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"&lt;(" + "|".join(ENTITIES) + r")&gt;", r"<\1>", escaped)


def wrap_untrusted(tag: str, text: str) -> str:
    """<tag>escaped text</tag>. Tag names are ours, never user input."""
    if not _TAG.match(tag):
        raise ValueError(f"Invalid tag name: {tag!r}")
    return f"<{tag}>{escape_untrusted(text)}</{tag}>"


def escape_strings(obj: Any) -> Any:
    """Escape every string inside a dict/list (e.g. profile JSON sent to the LLM)."""
    if isinstance(obj, str):
        return escape_untrusted(obj)
    if isinstance(obj, dict):
        return {escape_strings(k): escape_strings(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [escape_strings(v) for v in obj]
    return obj
