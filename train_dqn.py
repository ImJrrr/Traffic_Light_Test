"""
train_dqn.py - Deep Q-Network (DQN) agent for single-intersection traffic light control.

What this script does:
1. Trains one DQN agent per team seed on the shared SUMO environment.
2. Saves each trained model in results/DQN/.
3. Evaluates each model with the shared team evaluation function
   (same traffic scenarios, metrics and procedure as every other algorithm).
4. Saves a summary CSV with the results of every seed.

Part A uses the unmodified Stable-Baselines3 2.9.2 DQN constructor defaults.
The only constructor settings supplied explicitly are the common policy, environment,
reproducibility seed, and logging verbosity.
"""

import os
import pandas as pd
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from shared_env import (
    SEEDS, TOTAL_TIMESTEPS, set_global_seed,
    make_sumo_env, evaluate_policy_metrics, print_final_summary, get_results_dir
)

ALGO_NAME = "DQN"


def train_and_evaluate():
    all_seed_results = []

    for seed in SEEDS:
        print(f"\n--- Training {ALGO_NAME} | Seed {seed} ({TOTAL_TIMESTEPS} steps) ---")
        set_global_seed(seed)
        results_dir = get_results_dir(ALGO_NAME)
        train_env = make_sumo_env(algo_name=ALGO_NAME, seed=seed, is_eval=False)
        train_env = Monitor(
            train_env,
            filename=os.path.join(results_dir, f"training_log_seed_{seed}")
        )

        # Part A baseline: use the unmodified Stable-Baselines3 2.9.2
        # DQN defaults. Only seed is supplied for reproducibility.
        model = DQN(
            policy="MlpPolicy",
            env=train_env,
            seed=seed,
            verbose=0
        )

        model.learn(total_timesteps=TOTAL_TIMESTEPS)
        model.save(os.path.join(results_dir, f"trained_model_seed_{seed}"))
        train_env.close()

        # Deterministic policy (no random exploration) for evaluation
        def dqn_predict(raw_obs):
            action, _ = model.predict(raw_obs, deterministic=True)
            return int(action)

        metrics = evaluate_policy_metrics(dqn_predict, algo_name=ALGO_NAME, seed=seed)
        all_seed_results.append(metrics)
        print(f"Seed {seed} Eval -> Wait Time: {metrics['mean_waiting_time']:.2f}s | Queue: {metrics['mean_queue_length']:.2f}")

    df = pd.DataFrame(all_seed_results)
    df.to_csv(os.path.join(get_results_dir(ALGO_NAME), "summary.csv"), index=False)
    print_final_summary(df, ALGO_NAME)


if __name__ == "__main__":
    train_and_evaluate()
