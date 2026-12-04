"""
horizon/intake/service.py — connects the pure wizard logic to Supabase.

  read:  reader.load_household_json(client, user_id)   (as the user, RLS applies)
  write: writer.save_draft / writer.save_profile      (as horizon_writer)

user_id must come from the authenticated session (rule 4). The save functions
are injectable so the flow can be tested without a database.
The Streamlit UI (step 12) calls current(), back() and submit() only.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable, Optional

from horizon.db.reader import load_household_json
from horizon.intake import wizard
from horizon.intake.wizard import WizardResult


class IntakeService:
    def __init__(self, client, user_id: str,
                 save_profile_fn: Optional[Callable] = None,
                 save_draft_fn: Optional[Callable] = None,
                 load_fn: Callable = load_household_json,
                 current_year: Optional[int] = None):
        if save_profile_fn is None or save_draft_fn is None:
            from horizon.db import writer   # real writer only when not injected
            save_profile_fn = save_profile_fn or writer.save_profile
            save_draft_fn = save_draft_fn or writer.save_draft
        self.client = client
        self.user_id = user_id
        self._save_profile = save_profile_fn
        self._save_draft = save_draft_fn
        self._load = load_fn
        self.current_year = current_year or datetime.now(timezone.utc).year

    def current(self) -> WizardResult:
        """What to show now: the page to fill in, or 'complete' with the profile."""
        return wizard.next_step(self._load(self.client, self.user_id), self.current_year)

    def back(self, page_id: str) -> WizardResult:
        """Show an earlier page with its saved answers. Saves nothing."""
        return wizard.view_page(self._load(self.client, self.user_id), page_id, self.current_year)

    def submit(self, page_id: str, values: dict) -> WizardResult:
        """Check a whole page, save it if every box is valid, return what comes next.
        Nothing is saved when any box is wrong."""
        stored = self._load(self.client, self.user_id)
        result = wizard.submit_page(stored, page_id, values, self.current_year)
        action = result.save
        if action is not None:
            if action.kind == "draft":
                self._save_draft(user_id=self.user_id, draft=action.draft,
                                 changes=action.changes, source=action.source)
            else:
                self._save_profile(user_id=self.user_id, profile=action.profile,
                                   changes=action.changes, source=action.source)
        return result
