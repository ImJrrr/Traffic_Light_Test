"""
generate_replay.py - Record one evaluation episode per controller for the dashboard.

For every controller that has saved results (Fixed-Time, Q-Learning, DQN, A2C, PPO),
this script loads the trained model (or Q-table), plays ONE evaluation episode in the
shared SUMO environment, and records what happens at every 5-second decision step:
the chosen action, the active green phase, halted and moving vehicles per incoming lane,
the system mean waiting time, the number of vehicles that have left the network,
and how many vehicles are still queued outside the network waiting to be inserted.

Nothing is retrained and no result files are changed. Output:
    results/replay/replay_<Controller>.csv   (one row per decision step, 720 rows)

Run from the repository root:
    python dashboard/generate_replay.py
    python dashboard/generate_replay.py --episode-seed 10043   # another evaluation scenario
"""

import argparse
import os
import pickle
import shutil
import sys

import numpy as np
import pandas as pd

# Make the shared project modules importable when run as dashboard/generate_replay.py
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from shared_env import make_sumo_env  # noqa: E402  (same environment as every experiment)

REPLAY_DIR = os.path.join("results", "replay")
TEMP_ALGO_NAME = "_replay_tmp"   # make_sumo_env writes raw telemetry here; deleted at the end
INCOMING_LANES = ["n_t_0", "n_t_1", "e_t_0", "e_t_1", "s_t_0", "s_t_1", "w_t_0", "w_t_1"]


# ---------------------------------------------------------------------------
# Controllers: each returns a predict(obs) -> action function, or None if missing
# ---------------------------------------------------------------------------
def fixed_time_controller():
    """Same logic as run_fixed_time.py: next phase every 6 steps (30 s)."""
    counter = [0]

    def predict(obs):
        action = (counter[0] // 6) % 4
        counter[0] += 1
        return int(action)

    return predict


def q_learning_controller():
    path = os.path.join("results", "Q_Learning", "q_table_seed_42.pkl")
    if not os.path.exists(path):
        return None
    from train_qlearning import discretize_state   # reuse the exact state binning

    with open(path, "rb") as f:
        q_table = pickle.load(f)

    def predict(obs):
        values = q_table.get(discretize_state(obs))
        # Unseen state: the training default (all zeros) makes argmax pick action 0
        return 0 if values is None else int(np.argmax(values))

    return predict


def sb3_controller(algo_name):
    path = os.path.join("results", algo_name, "trained_model_seed_42.zip")
    if not os.path.exists(path):
        return None
    import stable_baselines3

    model = getattr(stable_baselines3, algo_name).load(path, device="cpu")

    def predict(obs):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    return predict


CONTROLLERS = {
    "Fixed_Time": fixed_time_controller,
    "Q_Learning": q_learning_controller,
    "DQN": lambda: sb3_controller("DQN"),
    "A2C": lambda: sb3_controller("A2C"),
    "PPO": lambda: sb3_controller("PPO"),
}


# ---------------------------------------------------------------------------
# Record one episode
# ---------------------------------------------------------------------------
def record_episode(predict, episode_seed):
    env = make_sumo_env(algo_name=TEMP_ALGO_NAME, seed=42, is_eval=True)
    base = env.unwrapped
    rows = []
    arrived = [0]

    try:
        obs, info = env.reset(seed=episode_seed)

        # Count arrivals after every SUMO simulation step (same method as shared_env.py)
        original_step = base._sumo_step

        def tracked_step():
            original_step()
            arrived[0] += int(base.sumo.simulation.getArrivedNumber())

        base._sumo_step = tracked_step
        signal = base.traffic_signals[base.ts_ids[0]]

        terminated = truncated = False
        while not (terminated or truncated):
            action = predict(obs)
            obs, reward, terminated, truncated, info = env.step(action)

            row = {
                "time": float(base.sim_step),
                "action": action,
                "green_phase": int(signal.green_phase),
                "is_yellow": bool(signal.is_yellow),
                "reward": float(reward),
                "system_mean_waiting_time": float(info["system_mean_waiting_time"]),
                "system_total_stopped": int(info["system_total_stopped"]),
                "arrived_cumulative": arrived[0],
                # Vehicles whose departure time has passed but that SUMO could not yet
                # insert because the entry lane is full (they are not in waiting time)
                "pending_insertion": len(base.sumo.simulation.getPendingVehicles()),
            }
            for lane in INCOMING_LANES:
                row[f"halt_{lane}"] = int(base.sumo.lane.getLastStepHaltingNumber(lane))
                row[f"veh_{lane}"] = int(base.sumo.lane.getLastStepVehicleNumber(lane))
            rows.append(row)
    finally:
        env.close()

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--episode-seed", type=int, default=10042,
                        help="SUMO seed of the evaluation episode to replay (default 10042 = episode 1)")
    parser.add_argument("--only", nargs="*", choices=list(CONTROLLERS),
                        help="Record only these controllers")
    args = parser.parse_args()

    os.makedirs(REPLAY_DIR, exist_ok=True)
    names = args.only or list(CONTROLLERS)

    for name in names:
        predict = CONTROLLERS[name]()
        if predict is None:
            print(f"[skip] {name}: no saved model/Q-table found")
            continue
        print(f"[run ] {name}: replaying evaluation episode (SUMO seed {args.episode_seed}) ...")
        df = record_episode(predict, args.episode_seed)
        df.insert(0, "episode_seed", args.episode_seed)
        out = os.path.join(REPLAY_DIR, f"replay_{name}.csv")
        df.to_csv(out, index=False)
        print(f"       saved {out} | mean wait {df.system_mean_waiting_time.mean():.2f} s "
              f"| arrived {df.arrived_cumulative.iloc[-1]} "
              f"| not yet inserted at end {df.pending_insertion.iloc[-1]}")

    shutil.rmtree(os.path.join("results", TEMP_ALGO_NAME), ignore_errors=True)


if __name__ == "__main__":
    main()
