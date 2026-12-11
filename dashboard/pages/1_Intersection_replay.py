"""
Intersection replay page.

Animated top-down view of the intersection, built from results/replay/replay_<Controller>.csv.
Those files record the real SUMO state (queues per lane, active green phase, waiting time)
at every 5-second decision step of evaluation episode 1, using the saved trained models.
They are created offline with:  python dashboard/generate_replay.py
This page only reads them; it does not run SUMO or any model.
"""

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[2]          # repository root
DASHBOARD_DIR = Path(__file__).resolve().parents[1]
REPLAY_DIR = ROOT / "results" / "replay"
VIEW_HTML = DASHBOARD_DIR / "intersection_view.html"

if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))
from ui_common import ALGORITHMS, algorithm_colors, apply_page_style, theme_type  # noqa: E402

# Folder name -> display name, in a fixed order so each controller keeps its colour.
CONTROLLERS = ALGORITHMS
COLORS = algorithm_colors()      # baseline neutral grey, RL methods in a CVD-checked order
YELLOW_TIME = 3                  # seconds of yellow between greens (shared_env.py: yellow_time=3)
PHASE_NAMES = {
    0: "N–S straight + right",
    1: "N–S left turn",
    2: "E–W straight + right",
    3: "E–W left turn",
}

st.set_page_config(page_title="Intersection replay", page_icon="🚦", layout="wide")
apply_page_style()
st.title("🎬 Intersection replay")
st.caption("Built from the recorded SUMO state at every 5-second decision step of the same evaluation "
           "episode, played back in your browser. Between two recorded steps the queues are animated smoothly "
           "and a phase change shows SUMO-RL's 3-second yellow; the numbers always show the recorded step. "
           "It is a replay of saved data, not a live SUMO simulation.")


@st.cache_data
def load_replays():
    replays = {}
    for folder, name in CONTROLLERS.items():
        path = REPLAY_DIR / f"replay_{folder}.csv"
        if path.exists():
            replays[name] = pd.read_csv(path)
    return replays


def color_scale(names):
    names = [n for n in CONTROLLERS.values() if n in set(names)]
    return alt.Scale(domain=names, range=[COLORS[n] for n in names])


replays = load_replays()
if not replays:
    st.warning("No replay files found in `results/replay/`. Create them from the repository root with "
               "`python dashboard/generate_replay.py` (needs SUMO and the training environment), "
               "then commit the CSV files.")
    st.stop()

available = list(replays)
default = [n for n in ["Fixed-Time", "PPO"] if n in available] or available[:2]
chosen = st.multiselect("Controllers to compare side by side (max 3)", available,
                        default=default, max_selections=3)
if not chosen:
    st.info("Pick at least one controller.")
    st.stop()

seeds = sorted({int(replays[n]["episode_seed"].iloc[0]) for n in chosen})
st.caption(f"Evaluation episode with SUMO seed {', '.join(map(str, seeds))}, identical traffic for every "
           "controller. Red squares are halted vehicles at the stop line, grey squares are moving vehicles "
           "on the approach, and the dot at each stop line is that lane's signal.")

# --- Animated intersection (drawn in the browser) ---
panels = [{"name": n, "color": COLORS[n], "rows": replays[n].to_dict(orient="records")} for n in chosen]
payload = {"panels": panels, "yellow_time": YELLOW_TIME, "theme": theme_type() or "auto"}
html = VIEW_HTML.read_text(encoding="utf-8").replace("__REPLAY_DATA__", json.dumps(payload))
# The viewer resizes its own frame to fit its content; this height is only the first paint
# (scrolling stays on as a fallback in case a host blocks the resize).
components.html(html, height=800 if len(chosen) <= 2 else 720, scrolling=True)

# --- Summary of this episode ---
st.subheader("This episode at a glance")
rows = []
for n in chosen:
    df = replays[n]
    rows.append({
        "Controller": n,
        "Mean waiting time (s)": round(df["system_mean_waiting_time"].mean(), 2),
        "Vehicles finished": int(df["arrived_cumulative"].iloc[-1]),
        "Phase changes / hour": int((df["green_phase"].diff() != 0).sum() - 1),
        "Not yet inserted at end": int(df["pending_insertion"].iloc[-1]) if "pending_insertion" in df else None,
    })
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# --- Phase usage ---
st.subheader("How each controller used the green phases")
phase_rows = []
for n in chosen:
    for phase, share in replays[n]["green_phase"].value_counts(normalize=True).items():
        phase_rows.append({"controller": n, "phase": PHASE_NAMES[int(phase)], "share": share})
order = [n for n in CONTROLLERS.values() if n in chosen]
phase_chart = alt.Chart(pd.DataFrame(phase_rows)).mark_bar(cornerRadiusEnd=4, height=14).encode(
    y=alt.Y("phase:N", title=None, sort=list(PHASE_NAMES.values())),
    yOffset=alt.YOffset("controller:N", sort=order),
    x=alt.X("share:Q", title="Share of the hour with this phase green", axis=alt.Axis(format="%")),
    color=alt.Color("controller:N", scale=color_scale(chosen), title="Controller"),
    tooltip=[alt.Tooltip("controller:N", title="Controller"), alt.Tooltip("phase:N", title="Phase"),
             alt.Tooltip("share:Q", title="Share of time", format=".1%")],
).properties(height=260)
st.altair_chart(phase_chart, width="stretch")

# --- Vehicles that could not enter the network ---
if all("pending_insertion" in replays[n] for n in chosen):
    st.subheader("Vehicles waiting to enter the network")
    pend = pd.concat([replays[n][["time", "pending_insertion"]].assign(controller=n) for n in chosen],
                     ignore_index=True)
    pend["minute"] = pend["time"] / 60
    hover = alt.selection_point(fields=["time"], nearest=True, on="pointerover", empty=False)
    line = alt.Chart(pend).mark_line(strokeWidth=2).encode(
        x=alt.X("minute:Q", title="Simulation time (minutes)"),
        y=alt.Y("pending_insertion:Q", title="Vehicles not yet inserted"),
        color=alt.Color("controller:N", scale=color_scale(chosen), title="Controller"),
    )
    rule = alt.Chart(pend).mark_rule(color="#999999").encode(
        x="minute:Q", opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("minute:Q", title="Minute", format=".1f"),
                 alt.Tooltip("controller:N", title="Controller"),
                 alt.Tooltip("pending_insertion:Q", title="Not yet inserted")],
    ).add_params(hover)
    st.altair_chart((line + rule).properties(height=260), width="stretch")
    st.caption("Vehicles whose departure time has passed but that SUMO could not insert because the entry "
               "lane was full. They are not included in the waiting-time metric, so a rising line means "
               "demand is higher than the intersection can serve.")
