# PPO Run Configuration

- Algorithm: PPO
- Training seed: 42
- Evaluation configuration seed: 42
- Training timesteps: 102400
- Evaluation episodes: 5
- Evaluation SUMO seeds: 10042, 10043, 10044, 10045, 10046
- Simulation duration: 3600 seconds per episode
- SUMO-RL version: 1.4.5
- Gymnasium version: 0.29.1
- Stable-Baselines3 version: 2.9.2
- Python version: 3.12 (patch version not captured)
- SUMO version：1.28.0
- Source commit SHA: Not captured at run time; exact training revision cannot be verified retrospectively. This does not change the stored CSV metrics, but it limits source-level reproducibility.
- Deviations from shared configuration: SUMO 1.28.0 was used; the DQN run record reports SUMO 1.29.0. The exact PPO source commit was not captured.
- Run date：2026-12-10
- Run status: Completed - episode CSV, summary CSV, model and Monitor log are present; source commit SHA and Python patch version were not captured.

Do not mark this run as complete until the episode CSV, summary CSV and expected model/Q-table files have been checked.
