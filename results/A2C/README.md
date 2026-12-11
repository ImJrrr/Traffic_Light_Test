# A2C — Part A Baseline Run Guide

This guide is written so the algorithm owner can complete the run and upload its results without separate instructions.

## 1. What you are responsible for

You are responsible only for `results/A2C/`.

For Part A, run the existing baseline script exactly as committed. Do not change hyperparameters, shared environment settings, evaluation seeds, metric definitions, or other algorithm scripts. If something fails, report the error instead of silently changing the experiment.

## 2. Get the correct project version

Open PowerShell / the VS Code terminal.

If you have already cloned the repository:

```powershell
git status
git fetch origin
git switch fix/reviewed-experiment-setup
git pull --ff-only origin fix/reviewed-experiment-setup
```

If you have not cloned it yet:

```powershell
git clone https://github.com/Sim12-hash/BMDS2114_Traffic_RL.git
cd BMDS2114_Traffic_RL
git switch --track origin/fix/reviewed-experiment-setup
```

If `git status` shows uncommitted work, commit or safely stash it before switching branches. Do not use `git reset --hard`.

## 3. Prepare the environment

Use Python 3.12 and install SUMO separately. SUMO must be available from the terminal (the `sumo` command should work); configure `SUMO_HOME` if your installation requires it.

From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, use a terminal where activation is permitted or ask the project lead for help; do not change the project's dependency versions.

Check the actual environment that will run the experiment:

```powershell
python --version
python -c "import stable_baselines3; print('Stable-Baselines3:', stable_baselines3.__version__)"
python -c "import gymnasium; print('Gymnasium:', gymnasium.__version__)"
python -m pip show sumo-rl
sumo --version
```

Expected Python/package versions for the shared baseline are Python 3.12, Stable-Baselines3 2.9.2, Gymnasium 0.29.1 and SUMO-RL 1.4.5. If your actual versions differ, stop and tell the project lead before training. Do not simply write the expected version into the record.

## 4. Record the exact source revision BEFORE running

From the repository root, run:

```powershell
git rev-parse HEAD
```

Copy the full commit SHA. Record it in `results/A2C/experiment_config.md` under `Source commit SHA`. Also record the actual SUMO version and the date you run the experiment. Keep the remaining shared settings unchanged unless the script genuinely used a different setting; document any deviation.

## 5. Run the baseline

Make sure the virtual environment is active and the terminal is at the repository root. Run:

```powershell
python train_a2c.py
```

Let the run finish. Do not close the terminal while SUMO is running. Run only one SUMO experiment at a time on a shared/local machine.

The shared Part A settings are:
- Training seed: 42
- Training budget: 102,400 environment steps
- Evaluation episodes: 5
- Evaluation SUMO seeds: 10042, 10043, 10044, 10045, 10046
- Stable-Baselines3 constructor defaults for A2C, except the explicitly set policy, environment, seed and verbosity

Do not use files from `part_b_candidates/` for this Part A baseline.

## 6. Check the generated files

After the script finishes, run:

```powershell
Get-ChildItem results/A2C
```

Expected outputs:

- `trained_model_seed_42.zip` — trained model
- `episodes_seed_42.csv` — five evaluation episode rows
- `summary.csv` — aggregate evaluation metrics
- `training_log_seed_42.monitor.csv` — SB3 Monitor training log
- `experiment_config.md` — completed run record

Open the two CSV files and check that the episode file contains five data rows and the summary contains the expected metrics. Review the terminal for errors. Only then change `Run status` in `experiment_config.md` to `Completed`. If the run failed or outputs are missing, leave it as `Failed` or `Pending` and tell the project lead.

Do not upload `raw_sumo/` telemetry files unless the project lead specifically requests them. Do not edit metric values manually.

## 7. Upload your results using your own branch

First check:

```powershell
git status
```

Create a branch for this algorithm (use the matching name below):

```powershell
git switch -c run/a2c-baseline
git add results/A2C/
git status
```

Confirm that only files inside `results/A2C/` are staged. Then commit and push:

```powershell
git commit -m "Add A2C Part A baseline results"
git push -u origin run/a2c-baseline
```

On GitHub, open a Pull Request:
- **Base branch:** `fix/reviewed-experiment-setup`
- **Compare branch:** `run/a2c-baseline`
- **Title:** `Add A2C Part A baseline results`

Do not merge the PR yourself. Tell the project lead the PR link so the results can be reviewed alongside the other algorithms.

## 8. If something goes wrong

Send the project lead:
1. The complete error message / terminal output.
2. Output of `python --version`, the SB3 version command above, `python -m pip show sumo-rl`, and `sumo --version`.
3. Output of `git rev-parse HEAD` and `git status`.

Do not change shared code or dependency versions to work around an error without agreement.
