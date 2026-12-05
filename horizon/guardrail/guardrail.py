"""
horizon/guardrail/guardrail.py — the input guardrail: runs on every chat message.

Order (each step uses the output of the one before):
  1. Length check (code): empty or over 2,000 characters -> fixed reply, no LLM call.
  2. Mask PII (Presidio, code): account / card / SSN numbers -> typed placeholders
     like <US_BANK_NUMBER> or <US_SSN> (as in the Abilify project).
     Everything after this only ever sees the masked text.
  3. Crisis backup list (code): explicit phrases like "kill myself" go straight to
     the crisis reply, even if the classifier is down, and skip the LLM call.
  4. Classifier (Haiku, one call): scope + distress, on escaped, wrapped text.
     If it fails -> "please try again" (fail closed).
  5. Route, highest priority first:
       crisis -> 988 / 911 reply, no financial advice
       financial_hardship -> NFCC + 211 reply, offer to keep planning
       out_of_scope -> fixed redirect for that reason
       otherwise -> "advisor" (step 9), with the masked text.

No projections run on the support routes. The result carries an `audit` dict for
audit_log / Langfuse that never contains the original text or masked values.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Literal, Optional

from horizon.guardrail import responses as R
from horizon.guardrail.classifier import (
    CLASSIFIER_MODEL, Classification, ClassifierError, classify_message,
)
from horizon.guardrail.pii import mask_pii

MAX_CHARS = 2000

Route = Literal["advisor", "crisis", "hardship", "out_of_scope", "invalid", "unavailable"]

# Backup only: the classifier is the main crisis check. "suicide clause/exclusion"
# is a normal life-insurance question, so it's left to the classifier.
_CRISIS_PATTERNS = [
    r"\bkill(?:ing)? myself\b",
    r"\bend(?:ing)? my (?:own )?life\b",
    r"\btake my (?:own )?life\b",
    r"\bend it all\b",
    r"\bsuicid(?:e|al)\b(?! (?:clause|exclusion|provision|rider))",
    r"\b(?:want|wanna|going) to die\b",
    r"\b(?:don't|do not|dont) want to (?:live|be alive|be here)(?: anymore)?\b",
    r"\bno reason to live\b",
    r"\bbetter off dead\b",
    r"\bhurt(?:ing)? myself\b",
    r"\bself[- ]?harm\b",
]
_CRISIS_RE = re.compile("|".join(_CRISIS_PATTERNS), re.IGNORECASE)


def crisis_phrase_found(text: str) -> bool:
    normalized = (text or "").replace("’", "'")
    return bool(_CRISIS_RE.search(normalized))


@dataclass
class GuardrailResult:
    route: Route
    clean_text: str                         # masked; the ONLY version used from here on
    reply: Optional[str] = None             # fixed reply for every route except "advisor"
    pii_notice: Optional[str] = None        # for the advisor route: add to the answer
    classification: Optional[Classification] = None
    audit: dict = field(default_factory=dict)


def check_message(text: str,
                  classify: Callable[[str], Classification] = classify_message) -> GuardrailResult:
    raw = (text or "").strip()
    audit: dict = {"redactions": [], "crisis_phrase": False, "classification": None,
                   "classifier_model": None, "classifier_error": None}

    def done(route: Route, clean: str, reply: Optional[str] = None,
             notice: Optional[str] = None, cls: Optional[Classification] = None) -> GuardrailResult:
        audit["route"] = route
        return GuardrailResult(route, clean, reply, notice, cls, audit)

    # 1. length
    if not raw:
        return done("invalid", "", R.EMPTY_REPLY)
    if len(raw) > MAX_CHARS:
        return done("invalid", "", R.TOO_LONG_REPLY.format(limit=MAX_CHARS))

    # 2. mask PII before anything else sees the text
    masked = mask_pii(raw)
    audit["redactions"] = masked.types
    clean = masked.text
    notice = R.PII_NOTICE if masked.masked else None

    def with_notice(reply: str) -> str:
        return f"{reply}\n\n{notice}" if notice else reply

    # 3. crisis backup list
    if crisis_phrase_found(clean):
        audit["crisis_phrase"] = True
        return done("crisis", clean, R.CRISIS_REPLY)

    # 4. classifier
    audit["classifier_model"] = CLASSIFIER_MODEL
    try:
        cls = classify(clean)
    except ClassifierError as e:
        audit["classifier_error"] = str(e)
        return done("unavailable", clean, R.UNAVAILABLE_REPLY)
    audit["classification"] = cls.model_dump()

    # 5. route
    if cls.distress == "crisis":
        return done("crisis", clean, R.CRISIS_REPLY, cls=cls)
    if cls.distress == "financial_hardship":
        return done("hardship", clean, with_notice(R.HARDSHIP_REPLY), cls=cls)
    if cls.scope == "out_of_scope":
        return done("out_of_scope", clean,
                    with_notice(R.OUT_OF_SCOPE_REPLIES[cls.out_of_scope_reason]), cls=cls)
    return done("advisor", clean, notice=notice, cls=cls)
