"""
Entry file for deploying the dashboard on Streamlit Community Cloud.

It runs the team's main dashboard (app.py in the repository root) unchanged, and Streamlit
adds the extra pages in dashboard/pages/ (e.g. the intersection replay) to the sidebar.

Why a separate entry file: Streamlit Cloud installs the requirements.txt that sits next to
the entry file first. dashboard/requirements.txt only lists the light packages the dashboard
needs, so the cloud does not install the heavy training stack (torch, SUMO-RL) from the root
requirements.txt.

Cloud settings:  Main file path = dashboard/Dashboard.py
Local run:       streamlit run dashboard/Dashboard.py   (or `streamlit run app.py` for the main page only)
"""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parents[1] / "app.py"), run_name="__main__")
