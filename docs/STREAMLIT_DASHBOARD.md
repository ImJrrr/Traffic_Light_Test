# Streamlit Dashboard

## Purpose

This dashboard is an offline analysis and presentation interface for the BMDS2114 Traffic Light Problem. It reads experiment CSVs saved in the repository and can display an authentic SUMO screen recording or screenshot.

It does not train algorithms, change model parameters, or control a live SUMO simulation.

## Required Python environment (Windows PowerShell)

Use Python **3.12.x**. Do not use an unverified global Python installation or Python 3.14 for this project. The dashboard has a lightweight dependency file and does not install the SUMO/RL training stack just to display saved results.

From the repository root:

```powershell
py -0p
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements-dashboard.txt
streamlit run dashboard/Dashboard.py
```

`streamlit run dashboard/Dashboard.py` opens the full dashboard (results and the intersection replay). `streamlit run app.py` still works and opens the results page on its own.

After activation, `python --version` should report Python 3.12.x. If PowerShell blocks activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

To verify the main packages:

```powershell
python -c "import streamlit, pandas, gymnasium, stable_baselines3; print('Streamlit', streamlit.__version__); print('Pandas', pandas.__version__); print('Gymnasium', gymnasium.__version__); print('SB3', stable_baselines3.__version__)"
```

The dashboard uses the same project dependency file plus Streamlit. SUMO itself is not required just to open the saved-results dashboard; SUMO is required to run or record a new simulation.

## Layout

There is no sidebar. The page links (**Results** and **Intersection replay**) are in the top-left of the header bar. On the Results page, the **Algorithm** picker and the **Refresh result files** button sit in a bar above the tabs; the algorithm picker drives the Overview, Training analysis and Episode details tabs. The app follows the viewer's light or dark system theme (`.streamlit/config.toml` sets the accent colour for both).

## Pages

- **Overview:** selected algorithm's main metrics, each with its change against the Fixed-Time baseline, and a file-presence checklist.
- **Algorithm comparison:** compare Part A algorithms that have readable summary CSVs, sorted best first, with ±1 evaluation SD whiskers where available.
- **Part B optimization:** inspect PPO hyperparameter tuning (`results/PPO_PartB/part_b_summary.csv` on common evaluation seeds 10042–10046, including requested vs actual rollout steps) and independent final test results (`results/PPO_PartB/independent_test_summary_20042_20046.csv` on unseen seeds 20042–20046). Charts use readable model names (for example *PPO cfg2 · n_steps 720 + entropy 0.01*) and share one scale; the tables keep the original `model_name` as *Model ID*.
- **Training analysis:** plot episode reward and a 10-episode moving average from SB3 Monitor logs or the Q-Learning training log. Incomplete Q-Learning episodes are excluded.
- **Episode details:** inspect evaluation episodes and download the selected CSV.
- **SUMO simulation:** upload an authentic SUMO screen recording/screenshot, or automatically display a media file placed in `assets/`.
- **Metric notes:** explains metric units and limitations.
- **Intersection replay (separate page):** animated replay of evaluation episode 1 for up to three controllers side by side. Queues are animated smoothly between the recorded 5-second steps, a phase change shows SUMO-RL's 3-second yellow, and the numbers always come from a recorded step. Keyboard: Space play/pause, ←/→ step, Home restart; click the waiting-time line to jump.

## SUMO media

The SUMO simulation page accepts MP4/MOV/M4V recordings and PNG/JPG screenshots. It also automatically looks for:

- `assets/sumo_demo.mp4`
- `assets/sumo_demo.gif`
- `assets/sumo_demo.png`

Create the recording by running the actual SUMO-GUI with the chosen controller and capturing the desktop using a screen recorder. Keep the algorithm name, configuration and evaluation seed with the recording so the demonstration is reproducible.

This is recorded media, not live embedded SUMO. A genuinely live interactive SUMO view would require a separate integration using a managed SUMO process, TraCI and frame streaming.

## Expected result files

For each algorithm:

- `results/<ALGORITHM>/summary.csv`
- `results/<ALGORITHM>/episodes_seed_42.csv`

Training charts use one of:

- `results/<ALGORITHM>/training_log_seed_42.monitor.csv`
- `results/Q_Learning/training_log_seed_42.csv`

The dashboard detects Fixed-Time, Q-Learning, DQN, A2C and PPO. It only displays algorithms with readable result files and never creates placeholder metrics.

## Metric interpretation

- Waiting time: time-averaged system mean waiting time returned by SUMO-RL.
- Queue: time-averaged halted vehicles on controlled incoming lanes divided by the number of controlled incoming lanes; unit: vehicles per incoming lane.
- Throughput: arrived vehicles per episode.
- Reward: sum of `diff-waiting-time` rewards; not a physical unit.
- Evaluation SD: variation across five evaluation episodes for one training seed, not across independent training runs.
- Fixed-Time has no training curve because it does not train.

## Refresh

After pulling new results, click **Refresh result files** above the tabs or restart Streamlit.
