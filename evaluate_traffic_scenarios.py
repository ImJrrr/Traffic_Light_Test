"""
Different-traffic (generalisation) test for Part B: evaluation only, no retraining.

Why this script exists
----------------------
Every model was trained and evaluated on one demand file,
single-intersection-gen.rou.xml: a constant flow that is heavy on the
East-West road (1,200 veh/h per E-W approach, 400 veh/h per N-S approach).
The SUMO seed changes driver behaviour between episodes, but those flows
insert vehicles at evenly spaced times, so every episode sees the same
volume and the same pattern. The seed tests alone cannot show how the
controllers cope with traffic they have never seen.

This script loads the ALREADY-TRAINED models and runs them on new demand
files. Nothing is retrained and no model or setting is chosen from these
results, so they are a clean test of generalisation.

Scenarios (each is built from the training file; only the flow rates
and time windows change)
---------------------------------------------------------------------
training_demand  The training demand, as a reference. On the default seeds
                 it repeats evaluate_independent_seeds.py, so it also
                 checks that this machine reproduces the saved numbers.
ns_heavy         The junction rotated 90 degrees: North-South becomes the
                 busy road (1,200 veh/h per approach) and East-West the
                 light one (400). Same total volume and turning mix.
rush_hour_surge  The training demand with every flow x1.5 between minute 20
                 and minute 40 (4,800 veh/h), then back to normal.
off_peak         The training demand at half volume (1,600 veh/h).

What is measured
----------------
The four existing metrics, defined exactly as in shared_env.evaluate_policy_metrics,
are reward, time-averaged system mean waiting time, average halted vehicles per
incoming lane and arrived vehicles. Two more are added:
  * vehicles_waiting_to_enter: vehicles whose departure time has passed but
    that SUMO could not yet insert because the entry lane was full. They are
    outside the network, so the waiting-time and queue metrics do not count
    them. Check this column before reading a low waiting time as a good result.
  * halted_per_ns_lane / halted_per_ew_lane: the queue metric split by road,
    and phase*_share: share of decision steps spent in each green phase.
    Together they show whether a controller moves green time to whichever
    road is busy, or keeps the pattern it learned in training.
  * mean_decision_ms: average time the controller takes to choose an action
    (inference speed, for the efficiency discussion).

Usage
-----
    python evaluate_traffic_scenarios.py                      # everything
    python evaluate_traffic_scenarios.py --scenarios ns_heavy rush_hour_surge
    python evaluate_traffic_scenarios.py --models fixed_time_30s part_a_default
    python evaluate_traffic_scenarios.py --build-routes-only  # just write the .rou.xml files
    python evaluate_traffic_scenarios.py --force              # ignore saved episode CSVs

Finished (scenario, model) pairs are saved as they complete and are reused on
the next run, so an interrupted run can simply be started again.

Outputs
-------
nets/2way-single-intersection/scenarios/<scenario>.rou.xml
results/PPO_PartB/scenario_test/<scenario>/<model>/episodes.csv
results/PPO_PartB/scenario_test/scenario_summary.csv
"""

import argparse
import copy
import os
import time
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from shared_env import make_sumo_env, N_EVAL_EPISODES
from evaluate_independent_seeds import (
    MODEL_PATHS,
    ENSEMBLE_MEMBERS,
    ENSEMBLE_TIEBREAKER,
    TEST_BASE_SEED,
)

EPISODE_SECONDS = 3600
NET_DIR = os.path.join("nets", "2way-single-intersection")
TRAINING_ROUTE_FILE = os.path.join(NET_DIR, "single-intersection-gen.rou.xml")
SCENARIO_ROUTE_DIR = os.path.join(NET_DIR, "scenarios")
OUT_DIR = os.path.join("results", "PPO_PartB", "scenario_test")
SUMMARY_PATH = os.path.join(OUT_DIR, "scenario_summary.csv")

SURGE_START, SURGE_END, SURGE_FACTOR = 1200, 2400, 1.5
OFF_PEAK_FACTOR = 0.5

# Rotating the junction 90 degrees moves each approach's demand to the next
# approach and keeps every movement type: east->west (straight) becomes
# north->south (straight), east->south (left) becomes north->east (left), etc.
ROTATE_90 = {"e": "n", "n": "w", "w": "s", "s": "e"}

SCENARIOS = {
    "training_demand": {
        "label": "Training demand",
        "description": "Same file as training: 3,200 veh/h, East-West heavy.",
    },
    "ns_heavy": {
        "label": "North-South heavy",
        "description": "Busy and quiet roads swapped: N-S 1,200 veh/h per approach, "
                       "E-W 400. Same 3,200 veh/h total.",
    },
    "rush_hour_surge": {
        "label": "Rush-hour surge",
        "description": f"Training demand, every flow x{SURGE_FACTOR} from "
                       f"{SURGE_START // 60} to {SURGE_END // 60} min.",
    },
    "off_peak": {
        "label": "Off-peak",
        "description": f"Training demand x{OFF_PEAK_FACTOR} (1,600 veh/h).",
    },
}

FIXED_TIME = "fixed_time_30s"
ENSEMBLE = "ppo_hard_voting_ensemble"
ALL_MODELS = [FIXED_TIME, *MODEL_PATHS.keys(), ENSEMBLE]


# ----------------------------------------------------------------------------
# Demand files
# ----------------------------------------------------------------------------
def scenario_route_file(scenario: str) -> str:
    if scenario == "training_demand":
        return TRAINING_ROUTE_FILE
    return os.path.join(SCENARIO_ROUTE_DIR, f"{scenario}.rou.xml")


def _format_rate(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.2f}"


def _flow_copy(flow, flow_id, rate, begin=None, end=None):
    """Copy a training flow, changing only id, rate and (optionally) its window.

    Every other attribute is kept exactly as in the training file, including
    the malformed 'departSp100000d' attribute (SUMO ignores it, so vehicles
    enter at speed 0 in training too). Keeping it means demand is the only
    thing that differs from training.
    """
    new = copy.deepcopy(flow)
    new.tail = None
    new.set("id", flow_id)
    new.set("vehsPerHour", _format_rate(rate))
    if begin is not None:
        new.set("begin", str(begin))
    if end is not None:
        new.set("end", str(end))
    return new


def build_scenario_routes():
    """Write the scenario .rou.xml files derived from the training demand."""
    root = ET.parse(TRAINING_ROUTE_FILE).getroot()
    routes = root.findall("route")
    # Only the first block of flows (begin=0) is active during a 3,600 s episode.
    flows = [f for f in root.findall("flow") if float(f.get("begin")) < EPISODE_SECONDS]
    rate_by_route = {f.get("route"): float(f.get("vehsPerHour")) for f in flows}

    def rotated_rate(route_id: str) -> float:
        # route ids look like "route_ns": origin n, destination s.
        origin, dest = route_id.split("_")[1]
        inverse = {v: k for k, v in ROTATE_90.items()}
        return rate_by_route[f"route_{inverse[origin]}{inverse[dest]}"]

    builders = {
        "ns_heavy": lambda f: [
            _flow_copy(f, f.get("id"), rotated_rate(f.get("route")))
        ],
        "off_peak": lambda f: [
            _flow_copy(f, f.get("id"), float(f.get("vehsPerHour")) * OFF_PEAK_FACTOR)
        ],
        "rush_hour_surge": lambda f: [
            _flow_copy(f, f"{f.get('id')}_before", float(f.get("vehsPerHour")),
                       begin=f.get("begin"), end=SURGE_START),
            _flow_copy(f, f"{f.get('id')}_surge", float(f.get("vehsPerHour")) * SURGE_FACTOR,
                       begin=SURGE_START, end=SURGE_END),
            _flow_copy(f, f"{f.get('id')}_after", float(f.get("vehsPerHour")),
                       begin=SURGE_END, end=f.get("end")),
        ],
    }

    os.makedirs(SCENARIO_ROUTE_DIR, exist_ok=True)
    written = []
    for scenario, build in builders.items():
        out = ET.Element("routes")
        out.append(ET.Comment(
            f" Generated by evaluate_traffic_scenarios.py from "
            f"single-intersection-gen.rou.xml. Scenario '{scenario}': "
            f"{SCENARIOS[scenario]['description']} Only flow rates and time windows "
            f"differ from the training file. "
        ))
        for route in routes:
            r = copy.deepcopy(route)
            r.tail = None
            out.append(r)
        new_flows = [g for f in flows for g in build(f)]
        # SUMO reads route files in departure order, so sort flows by begin time.
        new_flows.sort(key=lambda g: float(g.get("begin")))
        out.extend(new_flows)
        ET.indent(out, space="    ")
        path = scenario_route_file(scenario)
        ET.ElementTree(out).write(path, encoding="utf-8", xml_declaration=True)
        total = sum(float(g.get("vehsPerHour")) for g in new_flows
                    if float(g.get("begin")) <= 0 < float(g.get("end")))
        written.append((scenario, path, total))
    return written


# ----------------------------------------------------------------------------
# Controllers
# ----------------------------------------------------------------------------
def fixed_time_policy_factory():
    """30 s per phase (6 decision steps of 5 s), cycling phases 0-3.

    Same rule as run_fixed_time.py; a new counter for every episode.
    """
    step = [0]

    def act(_obs):
        action = (step[0] // 6) % 4
        step[0] += 1
        return int(action)

    return act


def load_controllers(requested):
    """Return {name: factory}, where factory() gives a fresh predict(obs) -> int."""
    factories = {}
    if FIXED_TIME in requested:
        factories[FIXED_TIME] = fixed_time_policy_factory

    needed = {m for m in requested if m in MODEL_PATHS}
    if ENSEMBLE in requested:
        needed.update(ENSEMBLE_MEMBERS)
    if not needed:
        return factories

    from stable_baselines3 import PPO
    from tune_ppo_part_b import make_voting_ensemble_fn

    models = {}
    for name in sorted(needed):
        path = MODEL_PATHS[name]
        if os.path.exists(path):
            models[name] = PPO.load(path, device="cpu")
        else:
            print(f"[SKIP] {name}: model not found at {path}")

    for name in requested:
        if name in models:
            model = models[name]
            factories[name] = (
                lambda m=model: (lambda obs: int(m.predict(obs, deterministic=True)[0]))
            )

    if ENSEMBLE in requested:
        if all(m in models for m in ENSEMBLE_MEMBERS):
            members = {m: models[m] for m in ENSEMBLE_MEMBERS}
            ensemble_fn = make_voting_ensemble_fn(members, ENSEMBLE_TIEBREAKER)
            factories[ENSEMBLE] = lambda: ensemble_fn
        else:
            print(f"[SKIP] {ENSEMBLE}: needs {ENSEMBLE_MEMBERS}")
    return factories


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def run_episodes(scenario: str, model_name: str, policy_factory, seeds):
    """Evaluate one controller on one scenario. Metric definitions match
    shared_env.evaluate_policy_metrics; the extra columns are explained above."""
    env = make_sumo_env(
        algo_name=os.path.join("PPO_PartB", "scenario_test", scenario, model_name),
        seed=seeds[0] - 10000,  # make_sumo_env adds 10000 for eval
        is_eval=True,
        route_file=scenario_route_file(scenario),
    )
    base_env = env.unwrapped
    n_lanes = sum(len(s.lanes) for s in base_env.traffic_signals.values())
    records = []
    try:
        for i, sumo_seed in enumerate(seeds):
            started = time.perf_counter()
            obs, _ = env.reset(seed=sumo_seed)
            predict = policy_factory()
            signal = next(iter(base_env.traffic_signals.values()))
            # Incoming lanes are named "<approach>_t_<index>", e.g. "n_t_0".
            ns_lanes = [l for l in signal.lanes if l[0] in "ns"]
            ew_lanes = [l for l in signal.lanes if l[0] in "ew"]
            terminated = truncated = False
            total_reward, waits, queues, backlog = 0.0, [], [], []
            halted_ns, halted_ew, phases = [], [], []
            decision_seconds = []
            counts = {"arrived": 0, "departed": 0, "loaded": 0}
            original = base_env._sumo_step

            def tracked():
                original()
                sim = base_env.sumo.simulation
                counts["arrived"] += int(sim.getArrivedNumber())
                counts["departed"] += int(sim.getDepartedNumber())
                counts["loaded"] += int(sim.getLoadedNumber())

            base_env._sumo_step = tracked
            try:
                while not (terminated or truncated):
                    t0 = time.perf_counter()
                    action = predict(obs)
                    decision_seconds.append(time.perf_counter() - t0)
                    obs, reward, terminated, truncated, info = env.step(action)
                    total_reward += float(reward)
                    waits.append(float(info["system_mean_waiting_time"]))
                    queues.append(float(info["agents_total_stopped"]) / n_lanes)
                    backlog.append(counts["loaded"] - counts["departed"])
                    lane_api = base_env.sumo.lane
                    halted_ns.append(np.mean([lane_api.getLastStepHaltingNumber(l) for l in ns_lanes]))
                    halted_ew.append(np.mean([lane_api.getLastStepHaltingNumber(l) for l in ew_lanes]))
                    phases.append(int(signal.green_phase))
            finally:
                base_env._sumo_step = original

            phase_share = np.bincount(phases, minlength=4) / len(phases)

            records.append({
                "episode": i + 1,
                "sumo_seed": sumo_seed,
                "episode_reward": total_reward,
                "time_averaged_system_mean_waiting_time": float(np.mean(waits)),
                "average_halted_vehicles_per_incoming_lane": float(np.mean(queues)),
                "arrived_vehicles": float(counts["arrived"]),
                "inserted_vehicles": float(counts["departed"]),
                "time_averaged_vehicles_waiting_to_enter": float(np.mean(backlog)),
                "vehicles_waiting_to_enter_at_end": float(backlog[-1]),
                "halted_per_ns_lane": float(np.mean(halted_ns)),
                "halted_per_ew_lane": float(np.mean(halted_ew)),
                # Share of decision steps spent in each green phase (the 3 s
                # yellow before a new phase counts towards the new phase).
                "phase0_ns_straight_share": float(phase_share[0]),
                "phase1_ns_left_share": float(phase_share[1]),
                "phase2_ew_straight_share": float(phase_share[2]),
                "phase3_ew_left_share": float(phase_share[3]),
                "mean_decision_ms": 1000.0 * float(np.mean(decision_seconds)),
                "episode_wall_s": time.perf_counter() - started,
            })
            r = records[-1]
            print(f"    seed {sumo_seed}: wait={r['time_averaged_system_mean_waiting_time']:.2f}s "
                  f"queue={r['average_halted_vehicles_per_incoming_lane']:.2f} "
                  f"arrived={r['arrived_vehicles']:.0f} "
                  f"waiting_to_enter(end)={r['vehicles_waiting_to_enter_at_end']:.0f} "
                  f"[{r['episode_wall_s']:.0f}s]", flush=True)
    finally:
        env.close()
    return pd.DataFrame(records)


def summarize(df: pd.DataFrame, scenario: str, model_name: str) -> dict:
    w = df["time_averaged_system_mean_waiting_time"]
    q = df["average_halted_vehicles_per_incoming_lane"]
    return {
        "scenario": scenario,
        "scenario_label": SCENARIOS[scenario]["label"],
        "model_name": model_name,
        "seeds": f"{int(df['sumo_seed'].min())}-{int(df['sumo_seed'].max())}",
        "episodes": len(df),
        "mean_reward": float(df["episode_reward"].mean()),
        "mean_waiting_time": float(w.mean()),
        "eval_std_waiting_time": float(w.std(ddof=1)) if len(df) > 1 else float("nan"),
        "mean_queue_length": float(q.mean()),
        "eval_std_queue_length": float(q.std(ddof=1)) if len(df) > 1 else float("nan"),
        "mean_throughput": float(df["arrived_vehicles"].mean()),
        "mean_inserted": float(df["inserted_vehicles"].mean()),
        "mean_waiting_to_enter": float(df["time_averaged_vehicles_waiting_to_enter"].mean()),
        "waiting_to_enter_at_end": float(df["vehicles_waiting_to_enter_at_end"].mean()),
        "halted_per_ns_lane": float(df["halted_per_ns_lane"].mean()),
        "halted_per_ew_lane": float(df["halted_per_ew_lane"].mean()),
        "ns_green_share": float(df["phase0_ns_straight_share"].mean()
                                + df["phase1_ns_left_share"].mean()),
        "mean_decision_ms": float(df["mean_decision_ms"].mean()),
    }


def add_comparisons(summary: pd.DataFrame) -> pd.DataFrame:
    """Waiting-time change vs Fixed-Time (same scenario) and vs the training demand
    (same model). Negative = less waiting."""
    out = summary.copy()
    fixed = out[out["model_name"] == FIXED_TIME].set_index("scenario")["mean_waiting_time"]
    train = out[out["scenario"] == "training_demand"].set_index("model_name")["mean_waiting_time"]
    out["wait_vs_fixed_time_pct"] = [
        100.0 * (w / fixed[s] - 1.0) if s in fixed.index else np.nan
        for s, w in zip(out["scenario"], out["mean_waiting_time"])
    ]
    out["wait_vs_training_demand_pct"] = [
        100.0 * (w / train[m] - 1.0) if m in train.index else np.nan
        for m, w in zip(out["model_name"], out["mean_waiting_time"])
    ]
    return out


def check_against_independent_test(df: pd.DataFrame, model_name: str):
    """On the training demand and default seeds, results should match
    evaluate_independent_seeds.py. Print the difference as a sanity check."""
    from evaluate_independent_seeds import EPISODE_DIRS
    saved = os.path.join(EPISODE_DIRS.get(model_name, ""), "episodes_test_20042_20046.csv")
    if not os.path.exists(saved):
        return
    ref = pd.read_csv(saved)
    if list(ref["sumo_seed"]) != list(df["sumo_seed"]):
        return
    col = "time_averaged_system_mean_waiting_time"
    diff = float((df[col] - ref[col]).abs().max())
    status = "matches" if diff < 1e-6 else f"differs by up to {diff:.4f} s"
    print(f"    check: {status} the saved independent-test result "
          "(a difference usually means a different SUMO version)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=ALL_MODELS)
    parser.add_argument("--base-seed", type=int, default=TEST_BASE_SEED,
                        help="first SUMO seed (default 20042, the independent test seeds)")
    parser.add_argument("--episodes", type=int, default=N_EVAL_EPISODES)
    parser.add_argument("--force", action="store_true", help="re-run pairs that already have results")
    parser.add_argument("--build-routes-only", action="store_true")
    args = parser.parse_args()

    for scenario, path, total in build_scenario_routes():
        print(f"Route file for {scenario}: {path} ({total:,.0f} veh/h at t=0)")
    if args.build_routes_only:
        return

    seeds = [args.base_seed + i for i in range(args.episodes)]
    controllers = load_controllers(args.models)
    os.makedirs(OUT_DIR, exist_ok=True)

    rows = []
    for scenario in args.scenarios:
        print(f"\n=== Scenario: {SCENARIOS[scenario]['label']}: {SCENARIOS[scenario]['description']}")
        for model_name in [m for m in ALL_MODELS if m in controllers]:
            csv_path = os.path.join(OUT_DIR, scenario, model_name, "episodes.csv")
            df = None
            if os.path.exists(csv_path) and not args.force:
                saved = pd.read_csv(csv_path)
                if list(saved["sumo_seed"]) == seeds:
                    print(f"  {model_name}: reusing {csv_path}")
                    df = saved
            if df is None:
                print(f"  {model_name}: seeds {seeds[0]}-{seeds[-1]}", flush=True)
                df = run_episodes(scenario, model_name, controllers[model_name], seeds)
                os.makedirs(os.path.dirname(csv_path), exist_ok=True)
                df.to_csv(csv_path, index=False)
                if scenario == "training_demand":
                    check_against_independent_test(df, model_name)
            rows.append(summarize(df, scenario, model_name))

    new = pd.DataFrame(rows)
    # Keep rows from earlier runs for pairs not evaluated this time.
    if os.path.exists(SUMMARY_PATH):
        old = pd.read_csv(SUMMARY_PATH)
        keep = ~old.set_index(["scenario", "model_name"]).index.isin(
            new.set_index(["scenario", "model_name"]).index)
        new = pd.concat([old.loc[keep, new.columns.intersection(old.columns)], new],
                        ignore_index=True)
    order = {s: i for i, s in enumerate(SCENARIOS)}
    morder = {m: i for i, m in enumerate(ALL_MODELS)}
    new = new.sort_values(by=["scenario", "model_name"],
                          key=lambda c: c.map(order if c.name == "scenario" else morder))
    summary = add_comparisons(new.drop(columns=[c for c in new.columns if c.startswith("wait_vs_")],
                                       errors="ignore"))
    summary.to_csv(SUMMARY_PATH, index=False)
    print(f"\nSaved {SUMMARY_PATH}\n")

    table = summary.pivot(index="model_name", columns="scenario", values="mean_waiting_time")
    table = table.reindex(index=[m for m in ALL_MODELS if m in table.index],
                          columns=[s for s in SCENARIOS if s in table.columns])
    print("Mean waiting time (s), lower is better:")
    print(table.round(2).to_string())
    backlog = summary.pivot(index="model_name", columns="scenario", values="waiting_to_enter_at_end")
    backlog = backlog.reindex(index=table.index, columns=table.columns)
    print("\nVehicles still waiting to enter the network at the end of the hour:")
    print(backlog.round(0).to_string())
    green = summary.pivot(index="model_name", columns="scenario", values="ns_green_share")
    green = green.reindex(index=table.index, columns=table.columns)
    print("\nShare of time with North-South green (phases 0 and 1):")
    print(green.round(2).to_string())


if __name__ == "__main__":
    main()
