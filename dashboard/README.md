# Dashboard files

| File | Purpose |
|---|---|
| `Dashboard.py` | Entry file for Streamlit Community Cloud. Runs the team's `app.py` (repo root) unchanged and adds the pages in `pages/`. |
| `pages/1_Intersection_replay.py` | Animated replay of one evaluation episode per controller, side by side, plus phase-usage and insertion-backlog charts. |
| `intersection_view.html` | Browser-side drawing and playback used by the replay page. |
| `requirements.txt` | Light dependencies for the dashboard only (Streamlit Cloud uses this one, not the root file). |
| `generate_replay.py` | Creates `results/replay/replay_<Controller>.csv` from the saved models. Needs SUMO + the training environment. |

## Deploy on Streamlit Community Cloud

1. Push this branch to GitHub (including `results/replay/*.csv`).
2. On share.streamlit.io choose **Create app → Deploy a public app from GitHub**.
3. Repository: `Sim12-hash/BMDS2114_Traffic_RL`, Branch: the branch you pushed, Main file path: `dashboard/Dashboard.py`.
4. Deploy. The app reads the CSV files in `results/`; it does not run SUMO or train anything.

## Run locally

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/Dashboard.py
```

## Update the replay after new models

From the repository root, in the training environment with `SUMO_HOME` set:

```bash
python dashboard/generate_replay.py
```

Each replay is evaluation episode 1 (SUMO seed 10042) and reproduces that episode's
waiting time and arrived vehicles in `results/<Controller>/episodes_seed_42.csv` exactly.
