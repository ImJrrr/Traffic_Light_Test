"""Preserved previous custom DQN hyperparameters.

This is a preserved configuration snapshot, not the Part A baseline.
The parameters should only be used for Part B experiments after a model
has been shortlisted. A previous custom configuration is not automatically
proof that it is optimal.
"""

"""
train_dqn.py - Deep Q-Network (DQN) agent for single-intersection traffic light control.

What this script does:
1. Trains one DQN agent per team seed on the shared SUMO environment.
2. Saves each trained model to results/.
3. Evaluates each model with the shared team evaluation function
   (same traffic scenarios, metrics and procedure as every other algorithm).
4. Saves a summary CSV with the results of every seed.

Fair comparison: seeds, training budget (TOTAL_TIMESTEPS), discount factor (GAMMA),
environment and evaluation all come from shared_env.py, so only the DQN-specific
settings below differ from the other algorithms.
"""

import pandas as pd
from stable_baselines3 import DQN
from shared_env import (
    SEEDS, TOTAL_TIMESTEPS, GAMMA, set_global_seed,
    make_sumo_env, evaluate_policy_metrics, print_final_summary
)

ALGO_NAME = "DQN_previous_tuned_candidate"


def train_and_evaluate():
    all_seed_results = []

    for seed in SEEDS:
        print(f"\n--- Training {ALGO_NAME} | Seed {seed} ({TOTAL_TIMESTEPS} steps) ---")
        set_global_seed(seed)
        train_env = make_sumo_env(algo_name=ALGO_NAME, seed=seed, is_eval=False)

        # Build DQN with 2-layer MLP neural network (64x64 neurons)
        model = DQN(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=1e-3,
            buffer_size=50_000,
            learning_starts=1_000,
            batch_size=64,
            gamma=GAMMA,                # Locked to 0.99
            exploration_fraction=0.3,
            exploration_final_eps=0.05,
            seed=seed,                  # Explicitly pass seed to SB3
            verbose=0
        )

        model.learn(total_timesteps=TOTAL_TIMESTEPS)
        model.save(f"results/model_{ALGO_NAME}_seed_{seed}")
        train_env.close()

        # Deterministic policy (no random exploration) for evaluation
        def dqn_predict(raw_obs):
            action, _ = model.predict(raw_obs, deterministic=True)
            return int(action)

        metrics = evaluate_policy_metrics(dqn_predict, algo_name=ALGO_NAME, seed=seed)
        all_seed_results.append(metrics)
        print(f"Seed {seed} Eval -> Wait Time: {metrics['mean_waiting_time']:.2f}s | Queue: {metrics['mean_queue_length']:.2f}")

    df = pd.DataFrame(all_seed_results)
    df.to_csv(f"results/summary_{ALGO_NAME}.csv", index=False)
    print_final_summary(df, ALGO_NAME)


if __name__ == "__main__":
    train_and_evaluate()
