# Experiment Results

Each algorithm has a dedicated folder:

- `Fixed_Time/`
- `Q_Learning/`
- `DQN/`
- `A2C/`
- `PPO/`

The experiment scripts save episode-level metrics and summary CSVs into the matching folder. Learning algorithms also save their model or Q-table and a training-progress log.

The root of this directory currently contains earlier SUMO per-step trace files and an older summary CSV from previous runs. They are preserved as historical artifacts, not as the standardized five-episode result tables for the current Part A comparison. In particular, do not use the older root-level `summary_Fixed_Time_Baseline.csv` as the current baseline: its queue metric uses an earlier definition and is not directly comparable to the current average halted vehicles per incoming lane.

Use the per-algorithm `episodes_seed_42.csv`, `summary.csv`, model/Q-table and run-specific `experiment_config.md` files for the current comparison.

See [the upload checklist](../docs/RESULTS_CHECKLIST.md) before committing new results.
