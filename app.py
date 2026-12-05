"""
Horizon: Streamlit entry point.   Run:  streamlit run app.py

No separate API: the app calls agent/graph.run_turn directly. The flow per browser session:
  1. not logged in      -> login / sign-up
  2. profile incomplete -> the intake wizard (new users) or the missing-boxes page
  3. otherwise          -> chat (left) + dashboard with what-if sliders (right)
"""
from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

from horizon.ui.pages import ensure_profile, render_login, render_main
from horizon.ui.services import real_services

load_dotenv()
st.set_page_config(page_title="Horizon", layout="wide")

if "services" not in st.session_state:          # tests put fake services here
    st.session_state["services"] = real_services()
svc = st.session_state["services"]

user_id = st.session_state.get("user_id")       # set only from the Supabase auth session
if not user_id:
    render_login(svc)
    st.stop()

profile = ensure_profile(svc, user_id)
if profile is None:                              # the wizard is on screen
    st.stop()

render_main(svc, user_id, profile)
