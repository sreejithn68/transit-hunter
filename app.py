"""
app.py — Transit Hunter (entry point; Streamlit Cloud runs this file).

The app is a window onto the automated TESS pipeline:
  * Leads (home)    — candidates the weekly sector search found, with Judge scores
  * The Judge       — how the learned score is doing and what it pays attention to
  * Check a star    — run the same search by hand on one star (to check a lead,
                      or any star someone mentions)

Run locally:  streamlit run app.py
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(page_title="Transit Hunter", page_icon="🪐", layout="wide")

nav = st.navigation([
    st.Page("views/leads.py", title="Leads", icon="🪐", default=True),
    st.Page("views/judge_page.py", title="The Judge", icon="🧑‍⚖️", url_path="judge"),
    st.Page("views/check.py", title="Check a star", icon="🔭", url_path="check"),
])
nav.run()
