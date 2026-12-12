import os
import glob
import random
import numpy as np
import torch
import pandas as pd
import gymnasium as gym
import sumo_rl

# ==============================================================================
# TEAM EXPERIMENTAL CONSTANTS
# A single training seed reduces runtime. Each reset receives a reproducible,
# incrementing SUMO seed so training episodes do not repeat one traffic stream.
# ==============================================================================
SEEDS = [42]
TOTAL_TIMESTEPS = 102_400       # 50 full PPO rollouts of 2048 steps
N_EVAL_EPISODES = 5
GAMMA = 0.99

# Stable, human-readable result folder names used by every experiment script.
RESULT_DIRS = {
    "Fixed_Time_Baseline": "Fixed_Time",
    "Tabular_QLearning": "Q_Learning",
    "DQN": "DQN",
    "A2C": "A2C",
    "PPO": "PPO",
}


def get_results_dir(algo_name: str) -> str:
    """Return the standardized output directory for an algorithm."""
    folder_name = RESULT_DIRS.get(algo_name, algo_name)
    path = os.path.join("results", folder_name)
    os.makedirs(path, exist_ok=True)
    return path


class EpisodeSeedWrapper(gym.Wrapper):
    """Give each environment reset a new, reproducible SUMO random seed."""

    def __init__(self, env, base_seed: int):
        super().__init__(env)
        self.next_seed = int(base_seed)

    def reset(self, *, seed=None, options=None):
        # Respect an explicitly supplied seed. Otherwise use the next seed
        # in this environment's deterministic episode sequence.
        actual_seed = self.next_seed if seed is None else int(seed)
        self.next_seed = actual_seed + 1
        return self.env.reset(seed=actual_seed, options=options)


def set_global_seed(seed: int):
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_sumo_env(algo_name: str, seed: int, is_eval: bool = False, use_gui: bool = False,
                  route_file: str = None):
    """Create the common, single-environment SUMO experiment setup.

    route_file is only passed by the different-traffic test
    (evaluate_traffic_scenarios.py). Training and every other evaluation leave
    it as None and use the standard demand file below.
    """

    net_file = "nets/2way-single-intersection/single-intersection.net.xml"
    if route_file is not None:
        if not os.path.exists(route_file):
            raise FileNotFoundError(f"Route file not found: {route_file}")
        custom_route = True
    else:
        route_file = "nets/2way-single-intersection/single-intersection-gen.rou.xml"
        custom_route = False

    if not custom_route and not os.path.exists(route_file):
        candidates = glob.glob("nets/2way-single-intersection/*.rou.xml")
        if not candidates:
            raise FileNotFoundError(
                "No SUMO route file found in nets/2way-single-intersection/"
            )
        route_file = candidates[0]

    # Keep all evaluation seeds separate from the training seed range.
    env_seed = int(seed + 10000 if is_eval else seed)
    mode_tag = "eval" if is_eval else "train"
    algorithm_results_dir = get_results_dir(algo_name)
    raw_results_dir = os.path.join(algorithm_results_dir, "raw_sumo")
    os.makedirs(raw_results_dir, exist_ok=True)
    csv_path = os.path.join(raw_results_dir, f"{mode_tag}_seed_{seed}")

    env = gym.make(
        "sumo-rl-v0",
        net_file=net_file,
        route_file=route_file,
        num_seconds=3600,
        delta_time=5,
        yellow_time=3,
        min_green=5,
        reward_fn="diff-waiting-time",
        add_system_info=True,
        add_per_agent_info=True,
        use_gui=use_gui,
        sumo_seed=env_seed,
        out_csv_name=csv_path
    )

    env.action_space.seed(env_seed)

    # The training or evaluation caller performs the first reset. This lets
    # the wrapper assign a distinct seed to every episode from the start.
    return EpisodeSeedWrapper(env, base_seed=env_seed)


def evaluate_policy_metrics(predict_fn, algo_name: str, seed: int):
    """
    Evaluate one policy over five reproducible episodes.

    Throughput is accumulated after every actual SUMO simulation step.
    This is required because one Gymnasium step may advance multiple SUMO
    simulation steps, and SUMO-RL 1.4.5 does not expose system_total_arrived
    in its info dictionary.
    """
    eval_env = make_sumo_env(
        algo_name=algo_name,
        seed=seed,
        is_eval=True,
        use_gui=False
    )

    base_env = eval_env.unwrapped
    num_incoming_lanes = sum(
        len(signal.lanes)
        for signal in base_env.traffic_signals.values()
    )
    if num_incoming_lanes <= 0:
        eval_env.close()
        raise RuntimeError("SUMO environment has no controlled incoming lanes.")

    episode_rewards = []
    episode_waiting_times = []
    episode_queue_lengths = []
    episode_throughputs = []
    episode_records = []

    try:
        for episode_index in range(N_EVAL_EPISODES):
            obs, info = eval_env.reset(
                seed=seed + 10000 + episode_index
            )

            terminated = False
            truncated = False
            total_reward = 0.0
            step_wait_times = []
            step_queues = []
            arrived_counter = [0]

            # Count arrivals after each SUMO simulationStep(), not merely
            # once per Gymnasium step (which may contain several SUMO steps).
            original_sumo_step = base_env._sumo_step

            def tracked_sumo_step():
                original_sumo_step()
                arrived_counter[0] += int(
                    base_env.sumo.simulation.getArrivedNumber()
                )

            base_env._sumo_step = tracked_sumo_step

            try:
                while not terminated and not truncated:
                    action = predict_fn(obs)
                    obs, reward, terminated, truncated, info = eval_env.step(action)

                    total_reward += float(reward)
                    step_wait_times.append(
                        float(info["system_mean_waiting_time"])
                    )
                    step_queues.append(
                        float(info["agents_total_stopped"]) / num_incoming_lanes
                    )
            finally:
                # Restore the original instance method before the next episode.
                base_env._sumo_step = original_sumo_step

            episode_wait = float(np.mean(step_wait_times))
            episode_queue = float(np.mean(step_queues))
            episode_throughput = float(arrived_counter[0])

            episode_rewards.append(total_reward)
            episode_waiting_times.append(episode_wait)
            episode_queue_lengths.append(episode_queue)
            episode_throughputs.append(episode_throughput)

            episode_records.append({
                "episode": episode_index + 1,
                "sumo_seed": int(seed + 10000 + episode_index),
                "episode_reward": total_reward,
                "time_averaged_system_mean_waiting_time": episode_wait,
                "average_halted_vehicles_per_incoming_lane": episode_queue,
                "arrived_vehicles": episode_throughput,
            })
    finally:
        eval_env.close()

    episode_details_path = os.path.join(
        get_results_dir(algo_name),
        f"episodes_seed_{seed}.csv"
    )
    pd.DataFrame(episode_records).to_csv(
        episode_details_path,
        index=False
    )

    return {
        "seed": int(seed),
        "mean_reward": float(np.mean(episode_rewards)),
        "mean_waiting_time": float(np.mean(episode_waiting_times)),
        "eval_std_waiting_time": float(
            np.std(episode_waiting_times, ddof=1)
        ),
        "mean_queue_length": float(np.mean(episode_queue_lengths)),
        "eval_std_queue_length": float(
            np.std(episode_queue_lengths, ddof=1)
        ),
        "mean_throughput": float(np.mean(episode_throughputs)),
    }

def print_final_summary(results_df, algo_name: str):
    """Print metrics with the correct interpretation for one or many seeds."""

    print(f"\n=== {algo_name} FINAL RESULTS ===")

    if algo_name == "Fixed_Time_Baseline":
        print(f"Evaluation configurations: {len(results_df)}")
        print(f"Evaluation episodes per configuration: {N_EVAL_EPISODES}")
        if len(results_df) == 1:
            row = results_df.iloc[0]
            print(
                "The ± values below are standard deviations across "
                f"{N_EVAL_EPISODES} evaluation episodes."
            )
            waiting_std = row["eval_std_waiting_time"]
            queue_std = row["eval_std_queue_length"]
        else:
            print("The ± values below are standard deviations across evaluation-configuration means.")
            waiting_std = results_df["mean_waiting_time"].std()
            queue_std = results_df["mean_queue_length"].std()
    elif len(results_df) == 1:
        row = results_df.iloc[0]
        print("Training seeds: 1")
        print(
            "The ± values below are standard deviations across "
            f"{N_EVAL_EPISODES} evaluation episodes."
        )
        waiting_std = row["eval_std_waiting_time"]
        queue_std = row["eval_std_queue_length"]
    else:
        print(f"Training seeds: {len(results_df)}")
        print("The ± values below are standard deviations across training-seed means.")
        waiting_std = results_df["mean_waiting_time"].std()
        queue_std = results_df["mean_queue_length"].std()

    print(
        f"Waiting Time: {results_df['mean_waiting_time'].mean():.2f} "
        f"± {waiting_std:.2f} s"
    )
    print(
        f"Queue Length: {results_df['mean_queue_length'].mean():.2f} "
        f"± {queue_std:.2f} vehicles per incoming lane"
    )
    print(
        f"Mean Throughput: {results_df['mean_throughput'].mean():.2f} "
        "arrived vehicles per episode"
    )
