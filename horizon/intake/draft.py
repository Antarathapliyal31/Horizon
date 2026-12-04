"""
horizon/intake/draft.py — a half-finished wizard, saved so the user can resume.

Rule 7: nothing is saved unless it passes Pydantic. IntakeDraft re-checks every
answer against its field's rules and the cross-field rules, and rejects unknown keys.
Stored in households.profile as {"draft": {"answers": {...}}}.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, model_validator

from horizon.intake.fields import FIELD_BY_ID, FieldError, cross_field_errors


class IntakeDraft(BaseModel):
    answers: dict[str, Any]

    @model_validator(mode="after")
    def every_answer_is_valid(self) -> "IntakeDraft":
        for key, value in self.answers.items():
            f = FIELD_BY_ID.get(key)
            if f is None:
                raise ValueError(f"Unknown intake field: {key!r}")
            try:
                self.answers[key] = f.validate(value)
            except FieldError as e:
                raise ValueError(f"{key}: {e}")
        errors = cross_field_errors(self.answers)
        if errors:
            key, msg = next(iter(errors.items()))
            raise ValueError(f"{key}: {msg}")
        return self

    def to_stored_json(self) -> dict:
        return {"draft": {"answers": self.answers}}
