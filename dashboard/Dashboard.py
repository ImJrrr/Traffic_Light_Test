"""
Entry file for deploying the dashboard on Streamlit Community Cloud.

It runs the team's main dashboard (app.py in the repository root) and the intersection replay
in dashboard/pages/ as two pages, with the page links in the top-left of the header bar instead
of a sidebar.

Why a separate entry file: Streamlit Cloud installs the requirements.txt that sits next to
the entry file first. dashboard/requirements.txt only lists the light packages the dashboard
needs, so the cloud does not install the heavy training stack (torch, SUMO-RL) from the root
requirements.txt.

Cloud settings:  Main file path = dashboard/Dashboard.py
Local run:       streamlit run dashboard/Dashboard.py   (or `streamlit run app.py` for the main page only)
"""

from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

st.set_page_config(page_title="Traffic RL Dashboard", page_icon="🚦", layout="wide")

pages = [
    st.Page(ROOT / "app.py", title="Results", icon=":material/insights:", default=True),
    st.Page(HERE / "pages" / "1_Intersection_replay.py", title="Intersection replay",
            icon=":material/traffic:", url_path="replay"),
]
st.navigation(pages, position="top").run()
