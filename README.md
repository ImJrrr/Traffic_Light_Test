# BMDS2114 Traffic Reinforcement Learning

A team project for experimenting with reinforcement-learning methods for traffic-signal control in a SUMO single-intersection environment.

## Project direction and workflow

The team's current project concept, assignment mapping, end-to-end workflow, proposed Part B experiments, possible Streamlit prototype and open team-agreement questions are documented in **[docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md)**.

Please review that document before we finalize the project scope. It is a proposal for team discussion; Part B tuning, robustness testing and the dashboard are not marked as completed until the corresponding experiments and prototype have actually been implemented and checked.

## Algorithms

- **Fixed-Time Baseline** — non-learning controller; no training stage.
- **Tabular Q-Learning** — custom tabular implementation.
- **DQN, A2C and PPO** — Stable-Baselines3 implementations.

## Repository layout

```text
BMDS2114_Traffic_RL/
├── README.md
├── requirements.txt
├── shared_env.py
├── run_fixed_time.py
├── train_qlearning.py
├── train_dqn.py
├── train_a2c.py
├── train_ppo.py
├── configs/
│   └── experiment_config.md
├── docs/
│   ├── README.md
│   ├── ALGORITHM_RESULT_TEMPLATE.md
│   ├── RESULTS_CHECKLIST.md
│   └── figures/
└── results/
    ├── Fixed_Time/
    ├── Q_Learning/
    ├── DQN/
    ├── A2C/
    └── PPO/
```

The repository also contains the SUMO network and route files under `nets/`. Existing root-level files in `results/` are earlier SUMO trace outputs; keep them as historical files and do not mix them with the standardized episode and summary CSVs in the algorithm folders.

## Environment setup

The project uses Python 3.12 and the package versions pinned in `requirements.txt`. SUMO is a separate system dependency and must be installed on each machine.

1. Install SUMO and make sure its executable and tools are available through your system `PATH`. Set `SUMO_HOME` if required by your SUMO installation.
2. From the repository root, create and activate a Python 3.12 virtual environment:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

3. Verify the active environment:

   ```powershell
   python --version
   python -c "import stable_baselines3; print(stable_baselines3.__version__)"
   python -c "import gymnasium; print(gymnasium.__version__)"
   python -m pip show sumo-rl
   sumo --version
   ```

4. Run one experiment at a time from the repository root:

   ```powershell
   python run_fixed_time.py
   python train_qlearning.py
   python train_dqn.py
   python train_a2c.py
   python train_ppo.py
   ```

Do not run multiple SUMO experiments simultaneously on the same machine unless the team has deliberately configured separate resources and output locations.

## Shared Part A experiment configuration

The current shared settings are documented in [configs/experiment_config.md](configs/experiment_config.md). Key settings:

| Setting | Value |
|---|---:|
| Training seed(s) | 42 |
| Training budget for each RL algorithm | 102,400 environment steps |
| Evaluation episodes per trained policy/configuration | 5 |
| Evaluation SUMO seeds | 10042, 10043, 10044, 10045, 10046 |
| SUMO episode duration | 3,600 seconds |
| SUMO-RL delta time | 5 seconds |
| Reward | `diff-waiting-time` |

Fixed-Time does not train a model. Its seed is an evaluation configuration seed, not a training seed.

DQN, A2C and PPO use the Stable-Baselines3 2.9.2 constructor defaults except for the explicitly supplied policy, environment, seed and verbosity. Q-Learning is a custom tabular implementation with its own documented settings.

## Results and required uploads

Each algorithm has its own folder under `results/`. The scripts save episode-level evaluation results and a summary CSV there. RL scripts also save their trained model or Q-table. Training-monitor logs are saved where implemented.

- `episodes_seed_42.csv`: one row per evaluation episode, including the SUMO seed and measured metrics.
- `summary.csv`: aggregated evaluation metrics.
- `trained_model_seed_42.zip`: Stable-Baselines3 model for DQN/A2C/PPO.
- `q_table_seed_42.pkl` and `q_table_seed_42.csv`: Q-Learning policy table.
- `training_log_seed_42.monitor.csv`: SB3 Monitor episode return/length log.
- `training_log_seed_42.csv`: Q-Learning episode log.
- `experiment_config.md`: exact settings and source commit used for that run.

See [docs/RESULTS_CHECKLIST.md](docs/RESULTS_CHECKLIST.md) before uploading results. For DQN/A2C/PPO, the algorithm-specific README is the complete step-by-step run guide.

## Metrics

- **Mean waiting time (seconds):** lower is generally better.
- **Mean queue length (halted vehicles per controlled incoming lane):** lower is generally better.
- **Mean throughput (arrived vehicles per episode):** higher is generally better, provided traffic demand and simulation horizon are identical.
- **Mean reward:** interpret according to the shared reward function; do not compare reward values as if they were the same physical unit as the other metrics.

The standard deviation reported for one training seed is calculated across its five evaluation episodes. It is **not** a standard deviation across independent training runs. One training seed is a runtime-saving limitation and must be disclosed in the report.

## Git workflow for the team

The team's working branch is `fix/reviewed-experiment-setup`. Before switching branches, check `git status` and commit or safely stash any local work.

Each teammate should:
1. Pull the latest working branch.
2. Create a personal algorithm branch (for example, `run/dqn-baseline`, `run/a2c-baseline` or `run/ppo-baseline`).
3. Run the algorithm and update only their own `results/<ALGORITHM>/` folder.
4. Push that personal branch and open a Pull Request **targeting** `fix/reviewed-experiment-setup`.
5. Send the PR link to the project lead for review.

Do not have multiple teammates push directly to the shared working branch. Do not merge the working branch into `main` until the team has reviewed all five algorithms and agreed to merge.

## Part B evaluation, figures, and Streamlit dashboard

- **Part B tuning & ensemble (`tune_ppo_part_b.py`):** Reuses saved Part A PPO and Part B `cfg1`/`cfg2`/`ensemble` checkpoints; pass `--include-cfg0` to run the optional isolated `n_steps=720, batch_size=64` single-factor control.
- **Independent final test seeds (`evaluate_independent_seeds.py`):** Evaluates saved controllers on five unseen SUMO seeds (`20042–20046`) without retraining, writing `results/PPO_PartB/independent_test_summary_20042_20046.csv`.
- **Different-traffic test (`evaluate_traffic_scenarios.py`):** Runs the saved Fixed-Time, PPO, cfg1, cfg2 and ensemble controllers, without retraining, on new demand built from the training file: `ns_heavy` (busy and quiet roads swapped), `rush_hour_surge` (×1.5 from minute 20 to 40) and `off_peak` (×0.5), plus the training demand as a reference. It writes the route files to `nets/2way-single-intersection/scenarios/` and the results to `results/PPO_PartB/scenario_test/scenario_summary.csv`. It also records vehicles that could not enter the network, queues per road and green-time share per phase. All four scenarios take about 15–30 minutes; finished pairs are reused if the run is interrupted (`--force` re-runs them).
- **Reproducible report figures (`generate_report_figures.py`):** Generates `docs/figures/fig1_sumo_eda.png` through `fig5_part_b_comparison.png` directly from committed route XML, training logs, and CSV summaries.
- **Extra report figures (`generate_extra_report_figures.py`):** Builds the phase-behaviour and before/after figures (report Figures 5 and 7) plus two different-traffic plots from the committed `results/replay/` and `results/PPO_PartB/scenario_test/` CSVs, saving them to `docs/figures/`. No SUMO or retraining needed.
- **Offline Streamlit dashboard (`app.py`):** Install `requirements-dashboard.txt` and run `streamlit run dashboard/Dashboard.py` (results plus the animated intersection replay) or `streamlit run app.py` (results page only) to inspect Part A, Part B, training curves, and per-episode diagnostics offline (see [docs/STREAMLIT_DASHBOARD.md](docs/STREAMLIT_DASHBOARD.md)).
