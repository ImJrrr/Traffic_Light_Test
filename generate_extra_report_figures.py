"""
Extra report figures for the phase-behaviour, different-traffic and before/after sections.

Inputs : results/replay/replay_*.csv                       (dashboard/generate_replay.py, seed 10042)
         results/PPO_PartB/scenario_test/scenario_summary.csv  (evaluate_traffic_scenarios.py)
         results/PPO_PartB/scenario_test/*/*/episodes.csv
Outputs: docs/figures/fig_phase_behaviour.png
         docs/figures/fig_scenario_waiting.png
         docs/figures/fig_scenario_adaptation.png
         docs/figures/fig_before_after_timeseries.png

Run from the repository root:  python generate_extra_report_figures.py
Styling matches generate_report_figures.py so the new figures sit with fig1-fig5.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = os.path.join("docs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
DPI = 300

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.grid": True,
    "grid.linestyle": ":",
    "grid.alpha": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Part A colours are the same as generate_report_figures.py.
PART_A = ["Fixed_Time", "Q_Learning", "DQN", "A2C", "PPO"]
PART_A_LABEL = {"Fixed_Time": "Fixed-Time", "Q_Learning": "Q-Learning", "DQN": "DQN", "A2C": "A2C", "PPO": "PPO"}
COLORS = {"Fixed-Time": "#7f7f7f", "Q-Learning": "#ff7f0e", "DQN": "#1f77b4", "A2C": "#2ca02c", "PPO": "#d62728"}

# Part B controllers in the scenario test (Fixed-Time is the grey reference, Default PPO keeps PPO red).
PART_B = ["fixed_time_30s", "part_a_default", "cfg1_nsteps720", "cfg2_nsteps720_ent001", "ppo_hard_voting_ensemble"]
PART_B_LABEL = {
    "fixed_time_30s": "Fixed-Time",
    "part_a_default": "Default PPO",
    "cfg1_nsteps720": "cfg1",
    "cfg2_nsteps720_ent001": "cfg2",
    "ppo_hard_voting_ensemble": "Ensemble",
}
PART_B_COLOR = {
    "fixed_time_30s": "#7f7f7f",
    "part_a_default": "#d62728",
    "cfg1_nsteps720": "#1f77b4",
    "cfg2_nsteps720_ent001": "#ff7f0e",
    "ppo_hard_voting_ensemble": "#9467bd",
}
SCENARIOS = ["training_demand", "rush_hour_surge", "ns_heavy", "off_peak"]
SCENARIO_LABEL = {
    "training_demand": "Training demand",
    "rush_hour_surge": "Rush-hour surge",
    "ns_heavy": "North-South heavy",
    "off_peak": "Off-peak",
}

# Phase colours: North-South in blues, East-West in oranges; through = dark, left = light.
PHASES = [
    ("Phase 0: N-S through/right", "#1f4e9a"),
    ("Phase 1: N-S left", "#8fb3e8"),
    ("Phase 2: E-W through/right", "#b35806"),
    ("Phase 3: E-W left", "#f1a340"),
]


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def load_replays():
    return {m: pd.read_csv(os.path.join("results", "replay", f"replay_{m}.csv")) for m in PART_A}


def phase_stats(df):
    g = df["green_phase"].astype(int).to_numpy()
    shares = [float(np.mean(g == p)) for p in range(4)]
    switches = int(np.sum(g[1:] != g[:-1]))
    return shares, switches


# --------------------------------------------------------------------------- phase behaviour (Section 5.4)
def fig_phase_behaviour(replays):
    names = [PART_A_LABEL[m] for m in PART_A]
    stats = [phase_stats(replays[m]) for m in PART_A]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    y = np.arange(len(names))[::-1]
    left = np.zeros(len(names))
    for p, (label, color) in enumerate(PHASES):
        vals = np.array([s[0][p] * 100 for s in stats])
        ax1.barh(y, vals, left=left, color=color, edgecolor="white", linewidth=1.5, label=label)
        for yi, l, v in zip(y, left, vals):
            if v >= 8:
                ink = "white" if p in (0, 2) else "black"
                ax1.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=8, color=ink)
        left += vals
    ax1.set_yticks(y)
    ax1.set_yticklabels(names)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of the 720 decision steps (%)")
    ax1.set_title("(a) Green time by phase")
    ax1.grid(axis="y", visible=False)
    ax1.legend(fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)

    sw = [s[1] for s in stats]
    ax2.barh(y, sw, color=[COLORS[n] for n in names], edgecolor="white")
    for yi, v in zip(y, sw):
        ax2.text(v + 4, yi, f"{v}", va="center", fontsize=8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(names)
    ax2.set_xlim(0, max(sw) * 1.18)
    ax2.set_xlabel("Phase switches in the 3,600 s episode")
    ax2.set_title("(b) Phase switches per hour")
    ax2.grid(axis="y", visible=False)

    fig.suptitle("Measured signal behaviour on evaluation seed 10042 (one 3,600 s episode per controller)", fontsize=11)
    fig.tight_layout()
    save(fig, "fig_phase_behaviour.png")


# --------------------------------------------------------------------------- scenario waiting time (Section 6.3)
def fig_scenario_waiting(summary):
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(SCENARIOS))
    width = 0.16
    for i, m in enumerate(PART_B):
        sub = summary[summary["model_name"] == m].set_index("scenario").loc[SCENARIOS]
        vals = sub["mean_waiting_time"].to_numpy()
        err = sub["eval_std_waiting_time"].to_numpy()
        xs = x + (i - 2) * width
        ax.bar(xs, vals, width, yerr=err, capsize=2.5, color=PART_B_COLOR[m], edgecolor="white", label=PART_B_LABEL[m])
        for xi, v, e in zip(xs, vals, err):
            ax.text(xi, v + e + 1.2, f"{v:.1f}", ha="center", fontsize=7, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([SCENARIO_LABEL[s] for s in SCENARIOS])
    ax.set_ylabel("Mean waiting time (s)")
    ax.set_ylim(0, 118)
    ax.legend(ncol=5, fontsize=8, loc="upper left")
    ax.set_title("Mean waiting time on untouched test seeds 20042-20046 under four demand patterns "
                 "(error bars: SD over 5 episodes; no retraining)", fontsize=10)
    fig.tight_layout()
    save(fig, "fig_scenario_waiting.png")


# --------------------------------------------------------------------------- scenario adaptation (Section 6.3)
def fig_scenario_adaptation(summary):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0))
    x = np.arange(len(SCENARIOS))
    shown = ["fixed_time_30s", "part_a_default", "ppo_hard_voting_ensemble"]
    width = 0.26
    for i, m in enumerate(shown):
        sub = summary[summary["model_name"] == m].set_index("scenario").loc[SCENARIOS]
        xs = x + (i - 1) * width
        share = sub["ns_green_share"].to_numpy() * 100
        ax1.bar(xs, share, width, color=PART_B_COLOR[m], edgecolor="white", label=PART_B_LABEL[m])
        for xi, v in zip(xs, share):
            ax1.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=7)
        backlog = sub["waiting_to_enter_at_end"].to_numpy()
        ax2.bar(xs, backlog, width, color=PART_B_COLOR[m], edgecolor="white", label=PART_B_LABEL[m])
        for xi, v in zip(xs, backlog):
            ax2.text(xi, v + 15, f"{v:.0f}", ha="center", fontsize=7)
    # demand share of North-South approaches in each scenario
    ns_demand = {"training_demand": 25, "rush_hour_surge": 25, "ns_heavy": 75, "off_peak": 25}
    for xi, s in zip(x, SCENARIOS):
        ax1.hlines(ns_demand[s], xi - 1.6 * width, xi + 1.6 * width, colors="black", linestyles="--", lw=1)
    ax1.plot([], [], "k--", lw=1, label="N-S share of demand")
    ax1.set_xticks(x)
    ax1.set_xticklabels([SCENARIO_LABEL[s] for s in SCENARIOS], fontsize=8)
    ax1.set_ylabel("Steps with North-South green (%)")
    ax1.set_ylim(0, 100)
    ax1.set_title("(a) Green time given to North-South")
    ax1.legend(fontsize=7.5, loc="upper left")

    ax2.set_xticks(x)
    ax2.set_xticklabels([SCENARIO_LABEL[s] for s in SCENARIOS], fontsize=8)
    ax2.set_ylabel("Vehicles still waiting to enter at t = 3,600 s")
    ax2.set_ylim(0, 1250)
    ax2.set_title("(b) Insertion backlog at the end of the hour")
    ax2.legend(fontsize=7.5, loc="upper right")
    fig.suptitle("How the controllers adapt to each demand pattern (means over test seeds 20042-20046)", fontsize=11)
    fig.tight_layout()
    save(fig, "fig_scenario_adaptation.png")


# --------------------------------------------------------------------------- before / after (Section 6.4)
def fig_before_after(replays):
    fixed, ppo = replays["Fixed_Time"], replays["PPO"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for df, name in ((fixed, "Fixed-Time"), (ppo, "PPO")):
        t = df["time"] / 60
        ax1.plot(t, df["system_total_stopped"], color=COLORS[name], lw=1.2, label=name)
        ax2.plot(t, df["pending_insertion"], color=COLORS[name], lw=2, label=name)
    ax1.set_xlabel("Simulation time (min)")
    ax1.set_ylabel("Halted vehicles in the network")
    ax1.set_ylim(bottom=0)
    ax1.set_title("(a) Halted vehicles at each 5 s decision step")
    ax1.legend(fontsize=8, loc="upper left")
    ax2.set_xlabel("Simulation time (min)")
    ax2.set_ylabel("Vehicles waiting to enter")
    ax2.set_ylim(bottom=0)
    ax2.set_title("(b) Vehicles not yet able to enter the network")
    ax2.annotate(f"{int(fixed['pending_insertion'].iloc[-1])}", (60, fixed["pending_insertion"].iloc[-1]),
                 xytext=(-22, 4), textcoords="offset points", fontsize=8)
    ax2.annotate(f"{int(ppo['pending_insertion'].iloc[-1])}", (60, ppo["pending_insertion"].iloc[-1]),
                 xytext=(-22, 4), textcoords="offset points", fontsize=8)
    ax2.legend(fontsize=8, loc="upper left")
    fig.suptitle("Before and after on evaluation seed 10042: Fixed-Time vs. Default PPO over one hour", fontsize=11)
    fig.tight_layout()
    save(fig, "fig_before_after_timeseries.png")


if __name__ == "__main__":
    replays = load_replays()
    summary = pd.read_csv(os.path.join("results", "PPO_PartB", "scenario_test", "scenario_summary.csv"))
    fig_phase_behaviour(replays)
    fig_scenario_waiting(summary)
    fig_scenario_adaptation(summary)
    fig_before_after(replays)
