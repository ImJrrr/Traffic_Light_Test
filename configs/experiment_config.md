# Shared Experiment Configuration

This file records the current Part A baseline configuration. If a run uses different settings, record the differences in that algorithm's own `experiment_config.md`; do not silently change the shared configuration.

## Reproducibility settings

| Item | Current setting |
|---|---|
| Python | 3.12 |
| SUMO-RL | 1.4.5 |
| Gymnasium | 0.29.1 |
| Stable-Baselines3 | 2.9.2 |
| Training seed(s) | `SEEDS = [42]` |
| Training budget | `TOTAL_TIMESTEPS = 102400` requested environment steps per RL algorithm (Part B `n_steps = 720` PPO runs complete 143 whole rollouts = `102,960` actual steps, +0.55%) |
| Evaluation episodes | `N_EVAL_EPISODES = 5` |
| Common evaluation SUMO seeds for training seed 42 | 10042–10046 (shared across Part A shortlisting and Part B comparison/tie-breaker selection; not an untouched final test set) |
| Independent final test SUMO seeds (Part B post-selection check) | 20042–20046 (via `evaluate_independent_seeds.py`, never used for training or selection) |
| Discount factor | `GAMMA = 0.99` (effective horizon $\approx 1/(1-\gamma) = 100$ steps $\approx 500$ s) |
| Simulation duration | 3600 seconds per episode |
| `delta_time` | 5 seconds |
| Yellow time | 3 seconds (explicit project setting; overrides SUMO-RL 1.4.5 default of 2 s) |
| Minimum green | 5 seconds |
| Reward function | `diff-waiting-time` |
| System/per-agent info | Enabled |

## SUMO executable version and provenance limitation

SUMO is installed separately from the Python packages and is not pinned by `requirements.txt`. Current algorithm run records show:

- DQN: SUMO 1.29.0.
- PPO: SUMO 1.28.0.
- Fixed-Time, Q-Learning and A2C: SUMO executable version not recorded in their current run-specific configuration files.

Therefore, the five experiments share the network, route file, episode duration, signal timing, evaluation seeds and metric definitions in this repository, but the exact SUMO executable build was not standardized or fully recorded for every run. Do not replace these entries with one invented common version. This limitation should be disclosed when interpreting algorithm comparisons. For a future strictly controlled rerun, install and record one exact SUMO version for every algorithm and rerun all affected experiments.

## Algorithm-specific settings

### Fixed-Time Baseline

- No model training is performed.
- The controller cycles through phases using a fixed action schedule.
- Seed 42 identifies the evaluation configuration; it is not a training seed.
- Results are evaluated over the same five SUMO evaluation seeds as the learning algorithms.

### Tabular Q-Learning

- Custom tabular implementation; it does not use Stable-Baselines3.
- Learning rate: `alpha = 0.1`.
- Discount factor: `GAMMA = 0.99`.
- Epsilon-greedy exploration decreases linearly from 1.00 to 0.05 over the first half of the training budget, then remains at 0.05.
- State representation: active phase, minimum-green flag and eight discretized lane-queue features.
- The current training budget is 102,400 environment steps.

### DQN, A2C and PPO

- Stable-Baselines3 version 2.9.2.
- Use `MlpPolicy`.
- Only policy, environment, seed and verbosity are explicitly passed to the algorithm constructors.
- Other constructor parameters retain the library defaults.
- PPO retains the default `n_steps = 2048`.

## Evaluation protocol

For each configured seed, the evaluator runs five episodes with SUMO seeds:

```text
training/evaluation base seed 42
episode 1 -> SUMO seed 10042
episode 2 -> SUMO seed 10043
episode 3 -> SUMO seed 10044
episode 4 -> SUMO seed 10045
episode 5 -> SUMO seed 10046
```

All algorithms must use the same evaluation seeds, simulation network, route file, simulation duration, traffic-signal timing constraints and metric definitions.

The evaluation reports:

- Episode reward
- Time-averaged system mean waiting time
- Average halted vehicles per controlled incoming lane
- Arrived vehicles per episode (throughput)

Throughput is accumulated from SUMO's arrived-vehicle count after each actual simulation step. Do not substitute a missing metric with zero.

## Interpretation limitation

The team currently uses one training seed (42) to reduce runtime. The five evaluation episodes estimate variability across the five evaluation traffic scenarios for that trained policy. They do not estimate variability across independent training runs. In the report, label the reported standard deviations accurately and disclose the single-training-seed limitation.

## Run-specific record

Each algorithm folder should contain an `experiment_config.md` copied from the template in `docs/RESULTS_CHECKLIST.md` and completed with:

- Algorithm and training seed (or evaluation configuration seed for Fixed-Time)
- Exact source commit SHA
- Python, SUMO, SUMO-RL, Gymnasium and Stable-Baselines3 versions as applicable
- Actual training timesteps
- Actual evaluation SUMO seeds
- Any deviations from this shared configuration
- Date/time and machine information if required by the assignment


## Traffic-demand horizon check

The configured route file is `nets/2way-single-intersection/single-intersection-gen.rou.xml`. Its first flow block has `begin=0` and `end=100000` seconds; the next block does not begin until 100000 seconds. The evaluation episode lasts 3600 seconds. Consequently, the current one-hour evaluation sees only the first block. Demand is asymmetric because route-specific `vehsPerHour` values differ, but flow rates do not change within the evaluated hour. Do not describe this as a Gaussian rush-hour curve or as an observed within-episode surge. If this project later uses a different route file or time horizon, update the run record and rerun the affected experiments.
