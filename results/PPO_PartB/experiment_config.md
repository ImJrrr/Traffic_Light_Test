# PPO Part B Run Configuration

- Algorithm: Proximal Policy Optimization (PPO) — Part B Refinement and Hard-Voting Ensemble
- Training seed: 42
- Common evaluation SUMO seeds: 10042, 10043, 10044, 10045, 10046 (shared with Part A shortlisting and ensemble tie-breaker selection; not an untouched final test set)
- Independent final test SUMO seeds (post-selection check via `evaluate_independent_seeds.py`): 20042, 20043, 20044, 20045, 20046
- Different-traffic test (`evaluate_traffic_scenarios.py`, no retraining): seeds 20042–20046 on the training demand plus three generated demand files (`ns_heavy`, `rush_hour_surge`, `off_peak`) in `nets/2way-single-intersection/scenarios/`; results in `scenario_test/scenario_summary.csv`. The committed scenario results were produced on Linux with Eclipse SUMO 1.29.0, SUMO-RL 1.4.5 and Gymnasium 0.29.1, using a NumPy re-implementation of the saved PPO policy networks' deterministic forward pass, because PyTorch was not available there. That setup reproduced every value in `independent_test_summary_20042_20046.csv` exactly. Its `mean_decision_ms` values are NumPy timings, not Stable-Baselines3 timings; re-run the script with Stable-Baselines3 to measure those.
- Requested training budget (`TOTAL_TIMESTEPS`): 102,400 environment steps per tuned configuration
- Actual completed rollout steps:
  - `part_a_default` (`n_steps=2048, batch_size=64, lr=3e-4, ent_coef=0.00`): 50 × 2,048 = 102,400 steps (142 full Monitor episodes = 102,240 logged steps + 160 partial steps)
  - `cfg1_nsteps720` (`n_steps=720, batch_size=90, lr=3e-4, ent_coef=0.00`): 143 × 720 = 102,960 steps (+560 steps, +0.55% overshoot because SB3 PPO completes whole rollouts)
  - `cfg2_nsteps720_ent001` (`n_steps=720, batch_size=90, lr=3e-4, ent_coef=0.01`): 143 × 720 = 102,960 steps (+560 steps, +0.55% overshoot)
  - Optional isolated control `cfg0_nsteps720_batch64` (`n_steps=720, batch_size=64, lr=3e-4, ent_coef=0.00`): run with `python tune_ppo_part_b.py --include-cfg0` (143 × 720 = 102,960 steps; SB3 uses 11 full minibatches of 64 plus 1 final minibatch of 16 per epoch)
- Simulation duration: 3,600 seconds per episode (`delta_time=5`, `yellow_time=3` [overrides SUMO-RL 1.4.5 default 2 s], `min_green=5`, `reward_fn="diff-waiting-time"`)
- Software stack: Python 3.12, SUMO-RL 1.4.5, Gymnasium 0.29.1, Stable-Baselines3 2.9.2, Eclipse SUMO 1.28.0
- Local verification hardware (tooling & figure generation): Intel(R) Core(TM) i3-1005G1 CPU @ 1.20GHz, 4 GB RAM (3.7 GB usable), Windows x64, Python 3.12.4, Eclipse SUMO 1.28.0
- Ensemble rule (`make_voting_ensemble_fn`): Majority vote across deterministic predictions of `part_a_default`, `cfg1_nsteps720`, and `cfg2_nsteps720_ent001`; on a 1–1–1 tie, falls back to `part_a_default` (selected by lowest waiting time on seeds 10042–10046).
- Wall-clock runtime note: `cfg2_nsteps720_ent001`'s recorded `train_time_min` (255.36 min) includes an ~11,588 s host sleep/suspend pause between episodes 116 and 117 in `training_log_seed_42.monitor.csv` (`t` jumps from 3,027.84 s to 14,616.36 s), so raw wall-clock duration is not pure CPU compute time.
