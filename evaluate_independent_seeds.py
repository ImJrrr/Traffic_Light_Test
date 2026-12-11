"""
Independent final-test evaluation for Part B (no retraining).

Why this script exists
----------------------
SUMO seeds 10042-10046 were used in Part A to shortlist PPO and in Part B to
compare cfg1/cfg2 and to pick the ensemble tie-breaker. They are therefore
"common evaluation seeds", not an untouched test set.

This script evaluates the ALREADY-TRAINED models on five NEW SUMO seeds
(20042-20046) that were never used for training or for any selection decision.
The ensemble keeps its original members and tie-breaker (part_a_default), so no
information from these seeds leaks into any choice.

Outputs
-------
results/PPO_PartB/independent_test_summary_20042_20046.csv
results/<model_dir>/episodes_test_20042_20046.csv
"""

import os
from collections import Counter

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from shared_env import make_sumo_env, N_EVAL_EPISODES

TEST_BASE_SEED = 20042  # episodes use SUMO seeds 20042..20046
TEST_SEEDS = [TEST_BASE_SEED + i for i in range(N_EVAL_EPISODES)]

MODEL_PATHS = {
    "part_a_default": os.path.join("results", "PPO", "trained_model_seed_42.zip"),
    "cfg0_nsteps720_batch64": os.path.join("results", "PPO_PartB", "cfg0_nsteps720_batch64", "trained_model_seed_42.zip"),
    "cfg1_nsteps720": os.path.join("results", "PPO_PartB", "cfg1_nsteps720", "trained_model_seed_42.zip"),
    "cfg2_nsteps720_ent001": os.path.join("results", "PPO_PartB", "cfg2_nsteps720_ent001", "trained_model_seed_42.zip"),
}
EPISODE_DIRS = {
    "fixed_time_30s": os.path.join("results", "PPO_PartB", "independent_test", "fixed_time_30s"),
    "part_a_default": os.path.join("results", "PPO"),
    "cfg0_nsteps720_batch64": os.path.join("results", "PPO_PartB", "cfg0_nsteps720_batch64"),
    "cfg1_nsteps720": os.path.join("results", "PPO_PartB", "cfg1_nsteps720"),
    "cfg2_nsteps720_ent001": os.path.join("results", "PPO_PartB", "cfg2_nsteps720_ent001"),
    "ppo_hard_voting_ensemble": os.path.join("results", "PPO_PartB", "ensemble_hard_voting"),
}
ENSEMBLE_MEMBERS = ["part_a_default", "cfg1_nsteps720", "cfg2_nsteps720_ent001"]
ENSEMBLE_TIEBREAKER = "part_a_default"  # fixed from the 10042-10046 stage


def evaluate_on_test_seeds(predict_fn, tag: str):
    """Same metric definitions as shared_env.evaluate_policy_metrics."""
    env = make_sumo_env(
        algo_name=os.path.join("PPO_PartB", "independent_test", tag),
        seed=TEST_BASE_SEED - 10000,  # make_sumo_env adds 10000 for eval
        is_eval=True,
    )
    base_env = env.unwrapped
    n_lanes = sum(len(s.lanes) for s in base_env.traffic_signals.values())
    records = []
    try:
        for i, sumo_seed in enumerate(TEST_SEEDS):
            obs, _ = env.reset(seed=sumo_seed)
            terminated = truncated = False
            total_reward, waits, queues, arrived = 0.0, [], [], [0]
            original = base_env._sumo_step

            def tracked():
                original()
                arrived[0] += int(base_env.sumo.simulation.getArrivedNumber())

            base_env._sumo_step = tracked
            try:
                while not (terminated or truncated):
                    obs, reward, terminated, truncated, info = env.step(predict_fn(obs))
                    total_reward += float(reward)
                    waits.append(float(info["system_mean_waiting_time"]))
                    queues.append(float(info["agents_total_stopped"]) / n_lanes)
            finally:
                base_env._sumo_step = original
            records.append({
                "episode": i + 1,
                "sumo_seed": sumo_seed,
                "episode_reward": total_reward,
                "time_averaged_system_mean_waiting_time": float(np.mean(waits)),
                "average_halted_vehicles_per_incoming_lane": float(np.mean(queues)),
                "arrived_vehicles": float(arrived[0]),
            })
    finally:
        env.close()
    return pd.DataFrame(records)


def summarize(df: pd.DataFrame, name: str):
    w = df["time_averaged_system_mean_waiting_time"]
    q = df["average_halted_vehicles_per_incoming_lane"]
    return {
        "model_name": name,
        "test_seeds": "20042-20046",
        "mean_reward": float(df["episode_reward"].mean()),
        "mean_waiting_time": float(w.mean()),
        "eval_std_waiting_time": float(w.std(ddof=1)),
        "mean_queue_length": float(q.mean()),
        "eval_std_queue_length": float(q.std(ddof=1)),
        "mean_throughput": float(df["arrived_vehicles"].mean()),
    }


def main():
    models = {}
    for name, path in MODEL_PATHS.items():
        if os.path.exists(path):
            models[name] = PPO.load(path, device="cpu")
        else:
            print(f"[SKIP] {name}: model not found at {path}")

    def single(model):
        return lambda obs: int(model.predict(obs, deterministic=True)[0])

    jobs = {"fixed_time_30s": None}  # evaluated by evaluate_fixed_time()
    for name, model in models.items():
        jobs[name] = single(model)

    members = [models[m] for m in ENSEMBLE_MEMBERS if m in models]
    if len(members) == len(ENSEMBLE_MEMBERS):
        fallback = models[ENSEMBLE_TIEBREAKER]

        def ensemble(obs):
            votes = [int(m.predict(obs, deterministic=True)[0]) for m in members]
            action, count = Counter(votes).most_common(1)[0]
            if count >= 2:
                return action
            return int(fallback.predict(obs, deterministic=True)[0])

        jobs["ppo_hard_voting_ensemble"] = ensemble

    rows = []
    for name, fn in jobs.items():
        out_dir = EPISODE_DIRS[name]
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, "episodes_test_20042_20046.csv")
        print(f"=== Evaluating {name} on seeds {TEST_SEEDS} ===")
        if name == "fixed_time_30s":
            df = evaluate_fixed_time()
        else:
            df = evaluate_on_test_seeds(fn, name)
        df.to_csv(csv_path, index=False)
        row = summarize(df, name)
        rows.append(row)
        print(f"  wait={row['mean_waiting_time']:.4f}  queue={row['mean_queue_length']:.4f}  thr={row['mean_throughput']:.1f}")

    out = os.path.join("results", "PPO_PartB", "independent_test_summary_20042_20046.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")


def evaluate_fixed_time():
    """Fixed-Time needs its phase counter reset at the start of every episode."""
    env = make_sumo_env(
        algo_name=os.path.join("PPO_PartB", "independent_test", "fixed_time_30s"),
        seed=TEST_BASE_SEED - 10000,
        is_eval=True,
    )
    base_env = env.unwrapped
    n_lanes = sum(len(s.lanes) for s in base_env.traffic_signals.values())
    records = []
    try:
        for i, sumo_seed in enumerate(TEST_SEEDS):
            obs, _ = env.reset(seed=sumo_seed)
            terminated = truncated = False
            step, total_reward, waits, queues, arrived = 0, 0.0, [], [], [0]
            original = base_env._sumo_step

            def tracked():
                original()
                arrived[0] += int(base_env.sumo.simulation.getArrivedNumber())

            base_env._sumo_step = tracked
            try:
                while not (terminated or truncated):
                    action = (step // 6) % 4
                    step += 1
                    obs, reward, terminated, truncated, info = env.step(int(action))
                    total_reward += float(reward)
                    waits.append(float(info["system_mean_waiting_time"]))
                    queues.append(float(info["agents_total_stopped"]) / n_lanes)
            finally:
                base_env._sumo_step = original
            records.append({
                "episode": i + 1,
                "sumo_seed": sumo_seed,
                "episode_reward": total_reward,
                "time_averaged_system_mean_waiting_time": float(np.mean(waits)),
                "average_halted_vehicles_per_incoming_lane": float(np.mean(queues)),
                "arrived_vehicles": float(arrived[0]),
            })
    finally:
        env.close()
    return pd.DataFrame(records)


if __name__ == "__main__":
    main()
