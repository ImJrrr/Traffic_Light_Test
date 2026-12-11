# Experiment Results Upload Checklist

Each algorithm owner should follow their algorithm-specific README from top to bottom. Those READMEs contain the complete clone/pull, environment setup, version checks, run, verification and GitHub PR instructions.

## Required for every algorithm

- [ ] Episode-level evaluation CSV (five data rows for the five evaluation episodes)
- [ ] Summary CSV with aggregate metrics
- [ ] Run-specific `experiment_config.md`
- [ ] Exact source commit SHA recorded BEFORE running; if it was not captured, write `Not captured at run time` and disclose the provenance limitation (do not guess or use the current commit)
- [ ] Actual Python, SUMO, SUMO-RL and Gymnasium versions recorded; if a historical version is unknown, mark it `Not recorded` rather than inferring it
- [ ] Actual Stable-Baselines3 version recorded for DQN/A2C/PPO; use N/A for Fixed-Time/Q-Learning
- [ ] Confirm evaluation SUMO seeds are 10042–10046 for base seed 42
- [ ] Confirm the shared network, route file, simulation duration and metric definitions were used
- [ ] Check for missing values and confirm unavailable metrics were not replaced with zero
- [ ] Review terminal output for errors
- [ ] Mark run status Completed only after output files are present and checked; keep missing runtime metadata explicitly noted even if the result artifacts are complete

## Additional files for learning algorithms

### Tabular Q-Learning
- [ ] Saved Q-table (`.pkl`)
- [ ] Human-readable Q-table export (`q_table_seed_42.csv`)
- [ ] Training episode log (`training_log_seed_42.csv`)

### DQN, A2C and PPO
- [ ] Saved Stable-Baselines3 model (`.zip`)
- [ ] SB3 Monitor training log (`training_log_seed_42.monitor.csv`)

## Fixed-Time Baseline

- [ ] Episode-level evaluation CSV
- [ ] Summary CSV
- [ ] Run configuration
- [ ] Do not upload a fake model or training log; Fixed-Time has no training stage

## Expected result folders

```text
results/
├── Fixed_Time/
├── Q_Learning/
├── DQN/
├── A2C/
└── PPO/
```

The scripts save outputs into their matching folders. Do not rename files or manually edit metric values. Do not upload `raw_sumo/` telemetry unless the project lead specifically requests it.

## GitHub collaboration workflow

Each algorithm owner must create a separate branch from the latest `fix/reviewed-experiment-setup` branch and upload only their own result folder. Example for DQN:

```powershell
git status
git fetch origin
git switch fix/reviewed-experiment-setup
git pull --ff-only origin fix/reviewed-experiment-setup
git switch -c run/dqn-baseline
git add results/DQN/
git status
git commit -m "Add DQN Part A baseline results"
git push -u origin run/dqn-baseline
```

Create a Pull Request with:
- Base: `fix/reviewed-experiment-setup`
- Compare: the owner's branch (for example, `run/dqn-baseline`)

Do not merge the PR. The project lead reviews the CSVs, model/log files and run configuration, then merges the PR into the working branch. Do not push three teammates' results directly to the same branch at the same time.

If there are local uncommitted changes, commit or safely stash them before switching branches. Never use `git reset --hard` as a shortcut.

## Algorithm-specific instructions

- [DQN run guide](../results/DQN/README.md)
- [A2C run guide](../results/A2C/README.md)
- [PPO run guide](../results/PPO/README.md)
- [Shared experiment configuration](../configs/experiment_config.md)
