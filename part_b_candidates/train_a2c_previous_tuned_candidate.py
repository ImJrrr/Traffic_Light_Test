"""Preserved previous custom A2C hyperparameters.

This is a preserved configuration snapshot, not the Part A baseline.
The parameters should only be used for Part B experiments after a model
has been shortlisted. A previous custom configuration is not automatically
proof that it is optimal.
"""

import pandas as pd
from stable_baselines3 import A2C
from shared_env import (
    SEEDS, TOTAL_TIMESTEPS, GAMMA, set_global_seed,
    make_sumo_env, evaluate_policy_metrics, print_final_summary
)

QUICK_TEST = False

if QUICK_TEST:
    SEEDS = [42]
    TOTAL_TIMESTEPS = 20_000
    ALGO_NAME = "A2C_quick_test8"
else:
    ALGO_NAME = "A2C_previous_tuned_candidate"


def train_and_evaluate():
    all_seed_results = []

    for seed in SEEDS:
        print(f"\n--- Training {ALGO_NAME} | Seed {seed} ({TOTAL_TIMESTEPS} steps) ---")
        set_global_seed(seed)
        train_env = make_sumo_env(algo_name=ALGO_NAME, seed=seed, is_eval=False)

        # Build synchronous Advantage Actor-Critic (A2C) model
        model = A2C(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=7e-4,
            n_steps=5,
            gamma=GAMMA,                # Locked to 0.99
            ent_coef=0.001,              # Encourages healthy action exploration
            seed=seed,                  # Explicitly pass seed to SB3
            verbose=1
        )

        model.learn(total_timesteps=TOTAL_TIMESTEPS)
        model.save(f"results/model_{ALGO_NAME}_seed_{seed}")
        train_env.close()

        # Deterministic policy for evaluation
        def a2c_predict(raw_obs):
            action, _ = model.predict(raw_obs, deterministic=True)
            return int(action)

        metrics = evaluate_policy_metrics(a2c_predict, algo_name=ALGO_NAME, seed=seed)
        print(f"Seed {seed} Eval -> Wait Time: {metrics['mean_waiting_time']:.2f}s | Queue: {metrics['mean_queue_length']:.2f}")
        all_seed_results.append(metrics)
    df = pd.DataFrame(all_seed_results)
    df.to_csv(f"results/summary_{ALGO_NAME}.csv", index=False)
        
    print_final_summary(df, ALGO_NAME)


if __name__ == "__main__":
    train_and_evaluate()