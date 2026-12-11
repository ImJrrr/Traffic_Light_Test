# Part A baseline and Part B refinement configuration

## Purpose
Part A compares the selected learning approaches before project-specific hyperparameter tuning. Part B records and evaluates refinements after shortlisting.

The assignment brief asks the team to train diverse approaches, compare performance, analyse errors, shortlist promising models, and then refine the model/system. It does not literally require the phrase "use every library default", but using a fixed, documented library baseline for the SB3 algorithms creates a clear separation between Part A and Part B.

## Part A
- Stable-Baselines3 version: 2.9.2 (pinned in requirements.txt).
- DQN: Stable-Baselines3 2.9.2 constructor defaults; only policy, environment, seed and verbosity are supplied.
- A2C: Stable-Baselines3 2.9.2 constructor defaults; only policy, environment, seed and verbosity are supplied.
- PPO: Stable-Baselines3 2.9.2 constructor defaults; only policy, environment, seed and verbosity are supplied. In particular, n_steps remains 2048.
- Tabular Q-Learning is implemented directly (not via Stable-Baselines3); its tabular learning rate and epsilon-greedy schedule remain explicit project settings.
- Training budget: 102,400 environment steps per algorithm. This is divisible by PPO's default 2,048-step rollout, A2C's default 5-step rollout, and DQN's 4-step training frequency.
- Training seed: 42. Each episode reset receives a reproducible incrementing SUMO seed.
- Evaluation: the same five held-out SUMO seeds are used for every algorithm.

## Preserved Part B candidate configurations
- part_b_candidates/train_dqn_previous_tuned_candidate.py preserves the team's previous custom DQN settings.
- part_b_candidates/train_a2c_previous_tuned_candidate.py preserves the team's previous custom A2C setting (ent_coef=0.001).
- These are candidate configurations, not proof of an improvement. They should only be evaluated after Part A has shortlisted a model, and then compared against that model's Part A baseline using the same test seeds and metrics.

## Important limitation
One training seed is a runtime-saving compromise. The five evaluation episodes measure variability across test traffic scenarios for one trained model; they do not estimate variability across independent training runs. The report must state this limitation and must not label the five-episode standard deviation as a multi-seed standard deviation.


## Actual Part B implementation and results (verified from code and CSV)

The current `tune_ppo_part_b.py` script uses the Part A PPO default as a comparison reference and evaluates two trained configurations:

| Configuration | n_steps | batch_size | learning_rate | ent_coef |
|---|---:|---:|---:|---:|
| Part A default PPO | 2048 | 64 | 3e-4 | 0.00 |
| cfg1_nsteps720 | 720 | 90 | 3e-4 | 0.00 |
| cfg2_nsteps720_ent001 | 720 | 90 | 3e-4 | 0.01 |

Both Part B candidate runs use the shared 102,400-step budget and the same five evaluation SUMO seeds. The implemented script does not run a 20,000-step proxy screen and does not test a 1e-4 learning rate. The comparison from Part A default to cfg1 changes both rollout length and batch size; cfg1 versus cfg2 isolates the entropy coefficient. Do not describe the whole sequence as a one-parameter-at-a-time ablation.

| Configuration | Mean wait (s) | SD (s) | Mean queue (veh/lane) | Queue SD | Throughput |
|---|---:|---:|---:|---:|---:|
| Part A default PPO | 10.5017 | 0.1555 | 6.2589 | 0.0239 | 2736.6 |
| cfg1_nsteps720 | 12.6705 | 0.1622 | 6.6154 | 0.0441 | 2862.4 |
| cfg2_nsteps720_ent001 | 11.0932 | 0.1554 | 6.3259 | 0.0473 | 2728.6 |
| Hard-voting ensemble | 10.3702 | 0.1713 | 6.2808 | 0.0362 | 2696.2 |

Neither single tuned configuration reduced mean waiting time relative to the Part A default. The ensemble had the lowest waiting-time mean by a small margin, but its throughput was lower and queue mean slightly higher than the default. Report this as a trade-off based on one training seed and five evaluation scenarios, not as proven generalization or a robust universal improvement.


## Current route-file horizon note

The evaluated route file uses a first flow block from 0 to 100,000 seconds, while each experiment runs for 3,600 seconds. Only that first block is active in the current one-hour episodes. Its route-specific flow rates are asymmetric but constant during the evaluated hour. The later route-file flow blocks do not create an intra-episode surge in the current experiments. Do not write that the current one-hour results were obtained under a Gaussian or time-varying rush-hour profile.
