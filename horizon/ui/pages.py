"""
horizon/ui/pages.py — the screens: login, the intake wizard, and the main page
(chat on the left, dashboard with what-if sliders on the right).

The screens only DRAW. Every decision lives elsewhere:
  - what's valid in the wizard: horizon/intake (Pydantic rules)
  - what an answer says: agent/graph.run_turn (guardrail, advisor, compliance, audit)
  - dashboard numbers: horizon/ui/logic.py (the same tools the advisor uses)
Saving a profile change from chat happens only when the user clicks Confirm.
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from agent.runner import merged_assumptions
from horizon.intake.wizard import FORM_ERROR
from horizon.ui import logic
from horizon.ui.progress import step_message
from tools.what_if import current_stocks_pct
from horizon.ui.services import AuthError, Services, new_thread_id

WELCOME = ("Hi! I'm Horizon. Ask me anything about your plan, for example "
           "\"Are we on track?\", \"What's our net worth?\" or \"What if we spend $55K a year?\"")
# While the profile is incomplete the chat still works: every message goes through the
# guardrail (crisis and hardship replies), and planning questions get "finish your profile".
# Clickable example questions under the welcome (plain questions: no numbers, so a click can
# never propose a profile change by itself).
SUGGESTIONS = ["Are we on track for retirement?", "What's our net worth?",
               "How can we lower our taxes?", "What should we watch out for?"]
GOAL_HINT = ("You can also tell me goals or changes, like \"We want to buy a $500K house in "
             "2029\". You'll confirm before anything is saved.")
ONBOARDING_WELCOME = ("Hi! I'm Horizon. Fill in your profile on the right so I can plan with "
                      "your real numbers. You can still write to me here at any time.")
DISCLAIMER = ("Horizon is an educational planning tool, not a licensed financial advisor. "
              "Projections are estimates, not guarantees.")
SEVERITY = {"high": ":red[**High**]", "medium": ":orange[**Medium**]", "low": ":gray[**Low**]"}


def show(text: str) -> str:
    """Make text safe for st.markdown: '$' would start a math formula, '<...>' would be
    hidden as HTML (our placeholders like <US_BANK_NUMBER> must stay visible), and a single
    newline would be ignored ("**What it means**" would run into its text)."""
    text = (text or "").replace("$", "\\$").replace("<", "&lt;").replace(">", "&gt;")
    return text.replace("\n", "  \n")


def _wide(fn) -> dict:
    """Full width for this Streamlit version: width="stretch" where the function supports
    it (newer versions), otherwise use_container_width=True (older versions)."""
    import inspect
    width = inspect.signature(fn).parameters.get("width")
    # Newer versions type it as `Width` (which allows "stretch"); older ones as an int.
    if width is not None and "Width" in str(width.annotation):
        return {"width": "stretch"}
    return {"use_container_width": True}


def _reset_session(keep=("services",)):
    for k in list(st.session_state.keys()):
        if k not in keep:
            del st.session_state[k]


# ---------------------------------------------------------------------------
# Login / sign-up
# ---------------------------------------------------------------------------

def render_login(svc: Services) -> None:
    st.title("Horizon")
    st.caption("Your retirement and money planning guide")
    login_tab, signup_tab = st.tabs(["Log in", "Sign up"])
    with login_tab:
        with st.form("login"):
            email = st.text_input("Email", key="login_email")
            password = st.text_input("Password", type="password", key="login_password")
            if st.form_submit_button("Log in", type="primary"):
                _auth(svc.sign_in, email, password)
    with signup_tab:
        with st.form("signup"):
            email = st.text_input("Email", key="signup_email")
            password = st.text_input("Password (at least 6 characters)", type="password",
                                     key="signup_password")
            if st.form_submit_button("Create account", type="primary"):
                _auth(svc.sign_up, email, password)


def _auth(fn, email: str, password: str) -> None:
    if not email or not password:
        st.error("Please enter your email and password.")
        return
    try:
        user_id = fn(email.strip(), password)
    except AuthError as e:
        st.error(str(e))
        return
    st.session_state["user_id"] = user_id          # from the auth session (rule 4)
    st.session_state["email"] = email.strip()
    st.rerun()


# ---------------------------------------------------------------------------
# Intake: the wizard for new users, the missing-boxes page for returning users
# ---------------------------------------------------------------------------

def ensure_profile(svc: Services, user_id: str):
    """Return the complete profile, or draw the onboarding screen and return None.

    Onboarding = the same two columns as the main page: chat on the left (so a person
    in crisis is never blocked by a form), the wizard or missing-details page on the right.
    """
    if st.session_state.get("profile") is not None:
        return st.session_state["profile"]
    result = st.session_state.get("intake_result") or svc.intake(user_id).current()
    if result.status == "complete":
        st.session_state["profile"] = result.profile
        st.session_state.pop("intake_result", None)
        return result.profile
    _sidebar(svc, None)
    chat_col, form_col = st.columns([3, 2], gap="large")
    with form_col:
        _render_wizard(svc, user_id, result)
    with chat_col:
        render_chat(svc, user_id, welcome=ONBOARDING_WELCOME)
    return None


def _field_widget(f, key: str):
    help_text = f.help or None
    if f.kind == "text":
        return st.text_input(f.label, value=f.value or "", key=key, help=help_text)
    if f.kind == "choice":
        values = [v for v, _ in f.options]
        labels = dict(f.options)
        return st.selectbox(f.label, values, index=values.index(f.value) if f.value in values else None,
                            format_func=lambda v: labels[v], placeholder="Choose one", key=key,
                            help=help_text)
    if f.kind == "year":
        return st.number_input(f.label, value=int(f.value) if f.value is not None else None,
                               min_value=1900, max_value=2150, step=1, key=key, help=help_text)
    if f.kind == "int":
        return st.number_input(f.label, value=int(f.value) if f.value is not None else None,
                               min_value=0, max_value=120, step=1, key=key, help=help_text)
    if f.kind == "money":
        return st.number_input(f.label, value=float(f.value) if f.value is not None else None,
                               min_value=0.0, step=1000.0, format="%.0f", key=key, help=help_text)
    return st.number_input(f.label, value=float(f.value) if f.value is not None else None,
                           min_value=0.0, max_value=100.0, step=0.5, key=key, help=help_text)


def _render_wizard(svc: Services, user_id: str, result) -> None:
    page = result.page
    if page.id == "gaps":
        st.subheader("A few details are missing")
        st.caption("Fill these in and you're ready to go.")
    else:
        st.subheader(page.title)
        st.progress(page.number / page.total, text=f"Step {page.number} of {page.total}")
    if FORM_ERROR in result.errors:
        st.error(result.errors[FORM_ERROR])

    with st.form(f"wizard-{page.id}"):
        values = {}
        fields = list(page.fields)
        i = 0
        while i < len(fields):
            f = fields[i]
            if not f.group:
                values[f.id] = _field_widget(f, key=f"w-{page.id}-{f.id}")
                if f.id in result.errors:
                    st.caption(f":red[{show(result.errors[f.id])}]")
                i += 1
                continue
            row = [g for g in fields[i:] if g.group == f.group]   # e.g. a debt's 3 boxes
            for col, g in zip(st.columns(len(row)), row):
                with col:
                    values[g.id] = _field_widget(g, key=f"w-{page.id}-{g.id}")
                    if g.id in result.errors:
                        st.caption(f":red[{show(result.errors[g.id])}]")
            i += len(row)
        cols = st.columns(2)
        back = cols[0].form_submit_button("Back", disabled=not page.can_go_back)
        nxt = cols[1].form_submit_button("Finish" if page.is_last else "Next", type="primary")

    intake = svc.intake(user_id)
    if back and page.back_to:
        st.session_state["intake_result"] = intake.back(page.back_to)
        st.rerun()
    if nxt:
        clean = {k: (v.strip() if isinstance(v, str) else v) for k, v in values.items()}
        st.session_state["intake_result"] = intake.submit(page.id, clean)
        st.rerun()


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

def render_main(svc: Services, user_id: str, profile) -> None:
    _sidebar(svc, profile)
    if st.session_state.get("view") == "profile":
        render_profile_page(svc, profile)
        return
    chat_col, dash_col = st.columns([3, 2], gap="large")
    with dash_col:                      # first, so "Explain this in chat" is seen by the chat
        render_dashboard(svc, profile)
    with chat_col:
        render_chat(svc, user_id)


def _sidebar(svc: Services, profile) -> None:
    """profile is None while onboarding: no names yet."""
    with st.sidebar:
        st.title("Horizon")
        if profile is not None:
            on_profile = st.session_state.get("view") == "profile"
            if st.button("Back to chat" if on_profile else "Your profile", key="profile_nav",
                         type="primary", **_wide(st.button)):
                st.session_state["view"] = None if on_profile else "profile"
                st.rerun()
        st.caption(st.session_state.get("email", ""))
        if profile is not None:
            st.write(" and ".join(m.name for m in profile.members))
            _suggestions()
        st.divider()
        if st.button("New chat", key="new_chat", **_wide(st.button)):
            st.session_state["thread_id"] = new_thread_id()
            for k in ("history", "details", "pending"):
                st.session_state.pop(k, None)
            st.rerun()
        if st.button("Sign out", key="sign_out", **_wide(st.button)):
            svc.sign_out()
            _reset_session()
            st.rerun()


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

def render_chat(svc: Services, user_id: str, welcome: str = WELCOME) -> None:
    st.subheader("Chat")
    if "thread_id" not in st.session_state:
        st.session_state["thread_id"] = svc.latest_thread(user_id) or new_thread_id()
    thread = st.session_state["thread_id"]
    if "history" not in st.session_state:
        st.session_state["history"] = [{"role": m["role"], "content": m["content"]}
                                       for m in svc.load_history(user_id, thread)]
    history = st.session_state["history"]

    box = st.container(height=580)
    with box:
        if not history:
            st.chat_message("assistant").markdown(show(welcome))
        for m in history:
            _message(m["role"], m["content"])
        if st.session_state.get("details"):
            _details(st.session_state["details"])
        _pending_update(svc, user_id)

    typed = st.chat_input("Ask about your plan...", key="chat_input")
    message = typed or st.session_state.pop("queued_question", None)
    if message:
        with box:
            st.chat_message("user").markdown(show(_masked(message)))
            with st.chat_message("assistant"):
                # Live progress instead of a silent spinner: one line per finished step.
                status = st.status("Working on your question...", expanded=True)

                def on_step(node, update):
                    line = step_message(node, update)
                    if line:
                        status.write(line)

                out = svc.run_turn(user_id, thread, message, on_step=on_step)
                status.update(label="Done", state="complete", expanded=False)
        # Show the MASKED question (e.g. <US_BANK_NUMBER>), as stored in the database.
        history.append({"role": "user", "content": out.get("question") or message})
        history.append({"role": "assistant", "content": out["answer"]})
        st.session_state["details"] = out
        if out.get("pending_update") is not None:
            st.session_state["pending"] = out["pending_update"]
        st.rerun()


def _masked(text: str) -> str:
    """The live copy of the question shown while the turn runs: masked the same way the
    guardrail masks it, so an account number never appears on screen, even for a second."""
    try:
        from horizon.guardrail.pii import mask_pii
        return mask_pii(text).text
    except Exception:
        return "(your message)"


def _message(role: str, content: str) -> None:
    """One chat message. In answers, the Assumptions section is folded into a small
    expander (the full text is what was saved and checked)."""
    with st.chat_message(role):
        before, assumptions, after = (logic.split_assumptions(content) if role == "assistant"
                                      else (content, "", ""))
        st.markdown(show(before))
        if assumptions:
            with st.expander("Assumptions"):
                st.markdown(show(assumptions))
        if after:
            st.markdown(show(after))


def _quiet_button_type() -> str:
    """'tertiary' (text-only, no box) where this Streamlit version has it, else 'secondary'."""
    import inspect
    ann = str(inspect.signature(st.button).parameters["type"].annotation)
    return "tertiary" if "tertiary" in ann else "secondary"


def _suggestions() -> None:
    """Sidebar: 'Try asking' with plain one-line questions, always visible, no clutter."""
    st.markdown("**Try asking**")
    kind = _quiet_button_type()
    for i, q in enumerate(SUGGESTIONS):
        if st.button(f"› {q}", key=f"suggest-{i}", type=kind):
            st.session_state["queued_question"] = q
            st.session_state["view"] = None          # from the profile page, go back to chat
            st.rerun()
    st.caption(show(GOAL_HINT))


def _details(out: dict) -> None:
    """'Behind the scenes' for the latest answer: good for the demo walkthrough."""
    with st.expander("How Horizon answered this"):
        st.markdown(f"**Route:** {out.get('route')}")
        tools = [t for t in (out.get("tool_results") or {})]
        st.markdown(f"**Tools run by code:** {', '.join(tools) if tools else 'none'}")
        st.markdown(f"**Sonnet calls:** {out.get('llm_calls', 0)}")
        for c in out.get("compliance") or []:
            line = f"**Compliance attempt {c['attempt']}:** {c['decision']}"
            if c.get("swaps"):
                line += f" (words swapped: {', '.join(c['swaps'])})"
            st.markdown(show(line))
            for issue in c.get("issues") or []:
                st.caption(show(issue))
        url = st.session_state["services"].trace_url(out.get("trace_id")) \
            if "services" in st.session_state else None
        if url:
            st.markdown(f"[Open the Langfuse trace]({url})")


def _pending_update(svc: Services, user_id: str) -> None:
    proposal = st.session_state.get("pending")
    if proposal is None:
        return
    st.info(show(proposal.confirmation))
    yes, no = st.columns(2)
    if yes.button("Confirm", key="confirm_update", type="primary", **_wide(st.button)):
        svc.apply_update(user_id, proposal)       # the ONLY place a chat change is saved
        st.session_state["history"].append(
            {"role": "assistant", "content": "Saved. Your plan now uses the new numbers."})
        _after_profile_change()
        st.rerun()
    if no.button("Cancel", key="cancel_update", **_wide(st.button)):
        st.session_state["history"].append(
            {"role": "assistant", "content": "Okay, I didn't change anything."})
        st.session_state.pop("pending", None)
        st.rerun()


def _after_profile_change() -> None:
    for k in ("pending", "profile", "baseline", "scenario"):
        st.session_state.pop(k, None)
    for k in [k for k in st.session_state.keys() if str(k).startswith("s-")]:
        del st.session_state[k]                   # sliders restart from the new plan


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

def _baseline(svc: Services, profile) -> dict:
    key = profile.model_dump_json()
    cached = st.session_state.get("baseline")
    if not cached or cached[0] != key:
        cached = (key, logic.baseline(profile, svc.current_year))
        st.session_state["baseline"] = cached
    return cached[1]


def _fan_chart(mc: dict, today: bool) -> None:
    df = logic.fan_chart_frame(mc, today_dollars=today)
    base = alt.Chart(df).encode(x=alt.X("year:Q", axis=alt.Axis(format="d", title="Year")))
    money = alt.Axis(format="$,.0f", title="Total savings (" +
                     ("today's dollars" if today else "future dollars") + ")")
    outer = base.mark_area(opacity=0.2).encode(y=alt.Y("p10:Q", axis=money), y2="p90:Q")
    inner = base.mark_area(opacity=0.4).encode(y="p30:Q", y2="p70:Q")
    median = base.mark_line(strokeWidth=2).encode(y="p50:Q")
    st.altair_chart((outer + inner + median).properties(height=220), **_wide(st.altair_chart))
    st.caption("All accounts added together, across 1,000 simulated markets. Middle line: "
               "the typical path. Dark band: 30th-70th percentile. Light band: 10th-90th "
               "percentile.")


def render_dashboard(svc: Services, profile) -> None:
    """Metrics on top, then tabs (Chart | What-if | Things to watch), so the column stays
    short: only one section shows at a time."""
    st.subheader("Your plan")
    base = _baseline(svc, profile)
    mc = base.get("monte_carlo")
    findings = base["plan_checker"]["findings"]
    bs = base["balance_sheet"]
    top = st.container()

    names = (["Chart", "What-if"] if mc is not None else []) + \
        [f"Things to watch ({len(findings)})"]
    tabs = dict(zip(names, st.tabs(names)))

    scenario = None
    if mc is not None:
        with tabs["What-if"]:            # first, so the metric and chart can show the change
            scenario = _sliders(svc, profile, base)
    shown_mc = scenario["monte_carlo"] if scenario and scenario["changes"] else mc

    with top:
        c1, c2 = st.columns(2)
        # Savings, not net worth, as the headline: the chart starts from it, and a
        # homeowner's net worth can look negative because home value isn't tracked.
        c1.metric("Savings and investments", f"${bs['total_assets']:,.0f}",
                  help="Cash, investments and retirement accounts: the money your plan can "
                       "spend. Your home is counted in net worth, below.")
        if mc is not None:
            before = mc["success_rate"] * 100
            after = shown_mc["success_rate"] * 100
            c2.metric("Chance your money lasts", f"{after:.1f}%",
                      delta=f"{after - before:+.1f} pts vs your plan" if shown_mc is not mc else None)
        if bs["total_liabilities"] > 0 or bs["home_value"] > 0:
            st.caption(show(logic.net_worth_line(bs)))

    if mc is not None:
        with tabs["Chart"]:
            today = st.toggle("Show in today's dollars", value=True, key="today_dollars")
            _fan_chart(shown_mc, today)
            with st.expander("Assumptions"):
                for a in merged_assumptions(base):
                    st.markdown(show(f"- {a['name']}: {a['value']} ({a['label']})"))

    with tabs[names[-1]]:
        if not findings:
            st.markdown("Nothing to flag right now.")
        for f in findings:
            st.markdown(f"{SEVERITY.get(f['severity'], '')} {show(f['message'])}")
        if mc is None:
            with st.expander("Assumptions"):
                for a in merged_assumptions(base):
                    st.markdown(show(f"- {a['name']}: {a['value']} ({a['label']})"))
    st.caption(DISCLAIMER)


def _pdf_button(svc: Services, profile) -> None:
    """Download my plan (PDF): built by code from the same numbers as the dashboard,
    cached per profile so it isn't rebuilt on every click."""
    from datetime import date
    key = profile.model_dump_json()
    cached = st.session_state.get("plan_pdf")
    if not cached or cached[0] != key:
        try:
            from horizon.ui.report import build_plan_pdf
            pdf = build_plan_pdf(profile, _baseline(svc, profile), svc.current_year)
        except Exception:
            st.caption("The PDF couldn't be created right now.")
            return
        cached = (key, pdf)
        st.session_state["plan_pdf"] = cached
    st.download_button("Download my plan (PDF)", data=cached[1], type="primary",
                       file_name=f"horizon-plan-{date.today():%Y-%m-%d}.pdf",
                       mime="application/pdf", key="plan_pdf_download")


def render_profile_page(svc: Services, profile) -> None:
    """Its own page (opened from the sidebar), read-only: what Horizon knows.
    Changes go through chat (validated, then Confirm)."""
    st.title("Your profile")
    _pdf_button(svc, profile)
    st.caption("What Horizon uses for every answer. To change something, tell Horizon in chat, "
               "for example \"my salary is now $90K\" or \"I paid off my car loan\". You'll "
               "confirm before it's saved.")
    for title, rows in logic.profile_tables(profile, svc.current_year).items():
        st.subheader(title)
        st.dataframe(pd.DataFrame(rows).astype(str), hide_index=True, **_wide(st.dataframe))
    st.subheader("Recent changes")
    try:
        changes = svc.load_changes(st.session_state.get("user_id", ""))
    except Exception:
        changes = None
    if changes is None:
        st.caption("Couldn't load the change history right now.")
    elif not changes:
        st.caption("No changes recorded yet.")
    else:
        st.dataframe(pd.DataFrame(logic.change_rows(changes)).astype(str), hide_index=True,
                     **_wide(st.dataframe))
    if st.button("Back to chat", key="profile_back"):
        st.session_state["view"] = None
        st.rerun()


def _sliders(svc: Services, profile, base: dict):
    goal = float(profile.retirement_spending_goal)
    # In thousands ("$60K"): "%d" formats work in every Streamlit version (a thousands
    # separator like "%,d" breaks the slider in some versions).
    start_k = int(round(goal / 1000))
    spending_k = st.slider("Yearly spending in retirement (today's dollars)", 10,
                           max(200, start_k * 2), start_k, step=1, format="$%dK", key="s-spend")
    spending = goal if spending_k == start_k else spending_k * 1000.0
    ret, ss = {}, {}
    for m in profile.members:
        if m.age + 1 <= 80:
            ret[m.name] = st.slider(f"{m.name}'s retirement age", m.age + 1, 80,
                                    m.retirement_age, key=f"s-ret-{m.name}")
        ss[m.name] = st.slider(f"{m.name} claims Social Security at", 62, 70, m.ss_claim_age,
                               key=f"s-ss-{m.name}")
    stocks = st.slider("Stocks in invested accounts (%)", 0, 100,
                       int(current_stocks_pct(profile)), step=5, key="s-stocks")

    key = (profile.model_dump_json(), spending, tuple(sorted(ret.items())),
           tuple(sorted(ss.items())), stocks)
    cached = st.session_state.get("scenario")
    if not cached or cached[0] != key:
        scenario = logic.slider_scenario(profile, svc.current_year, spending=spending,
                                         retirement_ages=ret, ss_ages=ss, stocks_pct=stocks)
        cached = (key, scenario)
        st.session_state["scenario"] = cached
    scenario = cached[1]

    st.info(show(logic.explain_change(base, scenario)))
    question = logic.whatif_question(scenario, profile)
    left, right = st.columns(2)
    if left.button("Explain this in chat", key="explain_whatif", disabled=question is None,
                   **_wide(st.button)):
        st.session_state["queued_question"] = question
    if right.button("Reset sliders", key="reset_sliders", **_wide(st.button)):
        for k in [k for k in st.session_state.keys() if str(k).startswith("s-")]:
            del st.session_state[k]
        st.session_state.pop("scenario", None)
        st.rerun()
    st.caption("Sliders only explore. Nothing is saved.")
    return scenario
