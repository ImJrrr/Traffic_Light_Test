"""
Generate every figure used in the report from committed source data.

Inputs : results/**/summary.csv, results/**/training_log_seed_42*.csv,
         results/PPO_PartB/*.csv, nets/2way-single-intersection/*.rou.xml,
         section_3_4_sumo_eda.png (produced by run_eda_visualization.py)
Outputs: docs/figures/fig1..fig5_*.png   (fig6 is a screenshot of the running dashboard)

Run from the repository root:  python generate_report_figures.py
"""

import os
import re
import shutil
import xml.etree.ElementTree as ET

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

ALGOS = [
    ("Fixed-Time", os.path.join("results", "Fixed_Time")),
    ("Q-Learning", os.path.join("results", "Q_Learning")),
    ("DQN", os.path.join("results", "DQN")),
    ("A2C", os.path.join("results", "A2C")),
    ("PPO", os.path.join("results", "PPO")),
]
COLORS = {"Fixed-Time": "#7f7f7f", "Q-Learning": "#ff7f0e", "DQN": "#1f77b4", "A2C": "#2ca02c", "PPO": "#d62728"}


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


# --------------------------------------------------------------------------- fig1
def fig1():
    src = "section_3_4_sumo_eda.png"
    if os.path.exists(src):
        shutil.copyfile(src, os.path.join(FIG_DIR, "fig1_sumo_eda.png"))
        print("copied fig1_sumo_eda.png")
    else:
        print("[SKIP] fig1: section_3_4_sumo_eda.png not found")


# --------------------------------------------------------------------------- fig2
def fig2():
    tree = ET.parse(os.path.join("nets", "2way-single-intersection", "single-intersection-gen.rou.xml"))
    routes = {r.get("id"): r.get("edges").split() for r in tree.getroot().iter("route")}
    rows = []
    for flow in tree.getroot().iter("flow"):
        if float(flow.get("begin")) != 0.0:
            continue  # only the first block is active during a 3600 s episode
        origin, dest = routes[flow.get("route")][0][0].upper(), routes[flow.get("route")][1][-1].upper()
        rows.append({"origin": origin, "dest": dest, "vph": float(flow.get("vehsPerHour"))})
    df = pd.DataFrame(rows)
    pivot = df.pivot_table(index="origin", columns="dest", values="vph", aggfunc="sum", fill_value=0)
    pivot = pivot.reindex(["N", "S", "E", "W"])
    totals = pivot.sum(axis=1)
    ns, ew = totals[["N", "S"]].sum(), totals[["E", "W"]].sum()

    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = np.zeros(len(pivot))
    palette = {"N": "#4c72b0", "S": "#55a868", "E": "#c44e52", "W": "#8172b2"}
    for dest in pivot.columns:
        vals = pivot[dest].values
        ax.bar(pivot.index, vals, bottom=bottom, label=f"to {dest}", color=palette[dest], edgecolor="white")
        for x, (v, b) in enumerate(zip(vals, bottom)):
            if v > 0:
                ax.text(x, b + v / 2, f"{int(v)}", ha="center", va="center", color="white", fontsize=8)
        bottom += vals
    for x, t in enumerate(totals.values):
        ax.text(x, t + 20, f"{int(t)}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xlabel("Approach (origin)")
    ax.set_ylim(0, 1400)
    ax.set_ylabel("Demand (vehicles/hour)")
    ax.set_title(f"Directional demand in the active route block\n"
                 f"North+South = {int(ns)} veh/h, East+West = {int(ew)} veh/h (1 : {ew / ns:.0f})", fontsize=10)
    ax.legend(title="Destination", ncol=2, fontsize=8, loc="upper left")
    save(fig, "fig2_directional_demand.png")
    print(f"  NS={ns}, EW={ew}")


# --------------------------------------------------------------------------- fig3
def load_curve(folder):
    mon = os.path.join(folder, "training_log_seed_42.monitor.csv")
    ql = os.path.join(folder, "training_log_seed_42.csv")
    if os.path.exists(mon):
        log = pd.read_csv(mon, comment="#")
        log["steps"] = log["l"].cumsum()
        return log["steps"], log["r"]
    if os.path.exists(ql):
        log = pd.read_csv(ql)
        log = log[log["episode_completed"].astype(str).str.lower().isin(["true", "1"])]
        return log["end_training_step"], log["episode_reward"]
    return None, None


def fig3():
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
    for ax, name in zip(axes.ravel(), ["Q-Learning", "DQN", "A2C", "PPO"]):
        folder = dict(ALGOS)[name]
        steps, reward = load_curve(folder)
        if steps is None:
            ax.set_title(f"{name} (no log)")
            continue
        ax.plot(steps, reward, color=COLORS[name], alpha=0.3, lw=0.8, label="Episode reward")
        ma = pd.Series(reward.values).rolling(10, min_periods=1).mean()
        ax.plot(steps, ma, color=COLORS[name], lw=1.8, label="10-episode moving average")
        ax.set_title(name)
        ax.legend(fontsize=8, loc="lower right")
    for ax in axes[1]:
        ax.set_xlabel("Cumulative environment steps")
    for ax in axes[:, 0]:
        ax.set_ylabel("Episode reward (diff-waiting-time)")
    fig.suptitle("Training curves (one training seed, 102,400 steps)", y=1.0)
    fig.tight_layout()
    save(fig, "fig3_training_curves.png")


# --------------------------------------------------------------------------- fig4
def fig4():
    rows = []
    for name, folder in ALGOS:
        s = pd.read_csv(os.path.join(folder, "summary.csv")).iloc[0]
        rows.append((name, s))
    names = [r[0] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    specs = [
        ("mean_waiting_time", "eval_std_waiting_time", "Mean waiting time (s)"),
        ("mean_queue_length", "eval_std_queue_length", "Halted vehicles per incoming lane"),
        ("mean_throughput", None, "Arrived vehicles per episode (y-axis truncated)"),
    ]
    for ax, (m, sd, label) in zip(axes, specs):
        vals = [r[1][m] for r in rows]
        err = [r[1][sd] for r in rows] if sd else None
        ax.bar(names, vals, yerr=err, capsize=3, color=[COLORS[n] for n in names])
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=30)
        if m == "mean_throughput":
            ax.set_ylim(min(vals) * 0.9, max(vals) * 1.03)
    axes[0].set_title("(a) Waiting time")
    axes[1].set_title("(b) Queue length")
    axes[2].set_title("(c) Throughput")
    fig.suptitle("Part A comparison on common evaluation seeds 10042-10046 (error bars: SD over 5 episodes)", y=1.03)
    fig.tight_layout()
    save(fig, "fig4_part_a_comparison.png")


# --------------------------------------------------------------------------- fig5
LABELS = {
    "part_a_default": "Part A default\n(2048/64/0.00)",
    "cfg0_nsteps720_batch64": "cfg0\n(720/64/0.00)",
    "cfg1_nsteps720": "cfg1\n(720/90/0.00)",
    "cfg2_nsteps720_ent001": "cfg2\n(720/90/0.01)",
    "ppo_hard_voting_ensemble": "Hard-voting\nensemble",
}


def fig5():
    common = pd.read_csv(os.path.join("results", "PPO_PartB", "part_b_summary.csv")).set_index("model_name")
    test_path = os.path.join("results", "PPO_PartB", "independent_test_summary_20042_20046.csv")
    test = pd.read_csv(test_path).set_index("model_name") if os.path.exists(test_path) else None
    order = [m for m in LABELS if m in common.index]
    specs = [
        ("mean_waiting_time", "eval_std_waiting_time", "Mean waiting time (s)"),
        ("mean_queue_length", "eval_std_queue_length", "Halted vehicles per incoming lane"),
        ("mean_throughput", None, "Arrived vehicles per episode (y-axis truncated)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    x = np.arange(len(order))
    width = 0.38
    for ax, (m, sd, label) in zip(axes, specs):
        c_vals = [common.loc[o, m] for o in order]
        c_err = [common.loc[o, sd] for o in order] if sd else None
        ax.bar(x - width / 2, c_vals, width, yerr=c_err, capsize=3, color="#4c72b0", label="Common eval seeds 10042-10046")
        if test is not None:
            t_vals = [test.loc[o, m] if o in test.index else np.nan for o in order]
            t_err = [test.loc[o, sd] if o in test.index else 0 for o in order] if sd else None
            ax.bar(x + width / 2, t_vals, width, yerr=t_err, capsize=3, color="#dd8452", label="Independent test seeds 20042-20046")
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[o] for o in order], fontsize=7)
        ax.set_ylabel(label)
        allv = [v for v in c_vals + (t_vals if test is not None else []) if not np.isnan(v)]
        lo, hi = min(allv), max(allv)
        ax.set_ylim(lo - (hi - lo) * 0.6 - 1e-9, hi + (hi - lo) * 0.35 + 1e-9)
    axes[0].legend(fontsize=7, loc="upper left")
    axes[0].set_title("(a) Waiting time")
    axes[1].set_title("(b) Queue length")
    axes[2].set_title("(c) Throughput")
    fig.suptitle("Part B: PPO ablation and ensemble (labels = n_steps / batch_size / ent_coef; y-axes truncated)", y=1.03)
    fig.tight_layout()
    save(fig, "fig5_part_b_comparison.png")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    if os.path.exists(os.path.join("results", "PPO_PartB", "part_b_summary.csv")):
        fig5()
