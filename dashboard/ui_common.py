"""
Shared names, colours, chart helpers and page styling for the Streamlit dashboard.

Used by app.py (repository root) and dashboard/pages/1_Intersection_replay.py so every
page shows the same display name and colour for each controller and Part B model.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

# results/<folder> -> display name. The order is fixed so each controller keeps its colour.
ALGORITHMS = {
    "Fixed_Time": "Fixed-Time",
    "Q_Learning": "Q-Learning",
    "DQN": "DQN",
    "A2C": "A2C",
    "PPO": "PPO",
}

# Baseline in neutral grey; RL methods in a colour-vision-deficiency-checked categorical order.
# Dark mode uses the same hues stepped for a dark surface (validated separately).
_COLORS_LIGHT = {
    "Fixed-Time": "#8a8a8a",
    "Q-Learning": "#257de0",
    "DQN": "#f47230",
    "A2C": "#00b894",
    "PPO": "#f2a600",
}
_COLORS_DARK = {
    "Fixed-Time": "#8a8a8a",
    "Q-Learning": "#338ced",
    "DQN": "#e76624",
    "A2C": "#00a888",
    "PPO": "#d28e05",
}

# Part B model identifiers (model_name column in results/PPO_PartB/*.csv) -> readable labels.
# Settings come from tune_ppo_part_b.py, evaluate_independent_seeds.py and run_fixed_time.py.
MODEL_LABELS = {
    "fixed_time_30s": "Fixed-Time · 30 s per phase",
    "part_a_default": "PPO · Part A default",
    "cfg0_nsteps720_batch64": "PPO cfg0 · n_steps 720, batch 64",
    "cfg1_nsteps720": "PPO cfg1 · n_steps 720, batch 90",
    "cfg2_nsteps720_ent001": "PPO cfg2 · n_steps 720 + entropy 0.01",
    "ppo_hard_voting_ensemble": "PPO · hard-voting ensemble",
}
# Story order for Part B charts and tables: baseline -> Part A -> tuned configs -> ensemble.
MODEL_ORDER = list(MODEL_LABELS)

# Summary-CSV metric columns -> how to show them.
METRICS = {
    "mean_waiting_time": {
        "label": "Waiting time", "unit": "s", "sd": "eval_std_waiting_time",
        "better": "lower", "fmt": ",.2f",
    },
    "mean_queue_length": {
        "label": "Queue length", "unit": "halted vehicles / incoming lane", "sd": "eval_std_queue_length",
        "better": "lower", "fmt": ",.2f",
    },
    "mean_throughput": {
        "label": "Throughput", "unit": "arrived vehicles / episode", "sd": None,
        "better": "higher", "fmt": ",.1f",
    },
    "mean_reward": {
        "label": "Mean episode reward", "unit": "reward units", "sd": None,
        "better": None, "fmt": ",.2f",
    },
}


def model_label(model_id) -> str:
    """Readable label for a Part B model identifier; unknown ids are tidied, never hidden."""
    key = str(model_id).strip()
    if key in MODEL_LABELS:
        return MODEL_LABELS[key]
    return key.replace("_", " ").strip().capitalize() or "Unnamed model"


def metric_title(metric: str) -> str:
    spec = METRICS[metric]
    return f"{spec['label']} ({spec['unit']})"


def better_hint(metric: str) -> str:
    better = METRICS[metric]["better"]
    if better == "lower":
        return "Lower is better."
    if better == "higher":
        return "Higher is better when demand and episode length are identical."
    return "Reward is not a physical unit; do not rank controllers on it alone."


def theme_type() -> str | None:
    """'light' or 'dark' when Streamlit reports the active theme, else None."""
    try:
        value = st.context.theme.type
    except Exception:
        return None
    return value if value in ("light", "dark") else None


def algorithm_colors() -> dict[str, str]:
    return _COLORS_DARK if theme_type() == "dark" else _COLORS_LIGHT


def ink_color() -> str:
    """Text ink for chart labels; Vega's default (black) disappears on Streamlit's dark background."""
    return "#e6e6e6" if theme_type() == "dark" else "#31333f"


def apply_page_style() -> None:
    """Small layout refinements on top of the Streamlit theme."""
    st.html(
        """
        <style>
          /* Navigation lives in the top bar now, so the page can start higher. */
          [data-testid="stMainBlockContainer"] { padding-top: 3.5rem; padding-bottom: 3rem; }
          /* Page title: a little tighter than Streamlit's default display size. */
          [data-testid="stMainBlockContainer"] h1 { font-size: 2.1rem; padding-bottom: 0.1rem; }
          /* Tabs: more breathing room between labels. */
          [data-testid="stTabs"] [data-testid="stTab"] { padding-left: 0.35rem; padding-right: 0.35rem; }
          /* Metric cards: keep long values on one line without an ellipsis at common widths. */
          [data-testid="stMetricValue"] { font-size: 1.9rem; }
        </style>
        """
    )


def bar_domain(*series: pd.Series) -> list[float]:
    """x-range from zero to the furthest bar end, with ~15% headroom so tip labels are never clipped."""
    values = pd.to_numeric(pd.concat(series, ignore_index=True), errors="coerce").dropna()
    lo, hi = (min(0.0, float(values.min())), max(0.0, float(values.max()))) if len(values) else (0.0, 0.0)
    return [lo * 1.15, hi * 1.15] if (lo or hi) else [0.0, 1.0]


def hbar_chart(
    data: pd.DataFrame,
    *,
    name_col: str,
    value_col: str,
    color_map: dict[str, str],
    x_title: str,
    value_format: str = ",.2f",
    sd_col: str | None = None,
    order: list[str] | None = None,
    domain: list[float] | None = None,
) -> alt.Chart:
    """Horizontal bar chart: full names on the y-axis, value at each bar tip, optional ±SD whisker.

    Pass the same `domain` to charts shown side by side so their bars are drawn on one scale.
    """
    frame = data[[name_col, value_col] + ([sd_col] if sd_col else [])].copy()
    frame = frame.rename(columns={name_col: "name", value_col: "value"})
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["value"])
    has_sd = bool(sd_col) and frame[sd_col].notna().any()
    if has_sd:
        frame = frame.rename(columns={sd_col: "sd"})
        frame["sd"] = pd.to_numeric(frame["sd"], errors="coerce").fillna(0.0)
        frame["low"] = frame["value"] - frame["sd"]
        frame["high"] = frame["value"] + frame["sd"]
    else:
        frame["low"] = frame["high"] = frame["value"]
    # The value label sits just past the bar tip (and past the whisker), on whichever side the bar grows.
    frame["label_x"] = frame["high"].where(frame["value"] >= 0, frame["low"])

    names = order or frame["name"].tolist()
    names = [n for n in names if n in set(frame["name"])]
    color_scale = alt.Scale(domain=names, range=[color_map.get(n, "#8a8a8a") for n in names])

    tooltip = [alt.Tooltip("name:N", title="Name"), alt.Tooltip("value:Q", title=x_title, format=value_format)]
    if has_sd:
        tooltip.append(alt.Tooltip("sd:Q", title="Evaluation SD (5 episodes)", format=",.3f"))

    base = alt.Chart(frame).encode(
        y=alt.Y("name:N", sort=names, title=None,
                axis=alt.Axis(labelLimit=360, labelFontSize=13, ticks=False, domain=False, labelPadding=8)),
    )
    domain = domain or bar_domain(frame["low"], frame["high"])
    bars = base.mark_bar(cornerRadiusEnd=4, size=22).encode(
        x=alt.X("value:Q", title=x_title, scale=alt.Scale(domain=domain, nice=False),
                axis=alt.Axis(tickCount=6)),
        color=alt.Color("name:N", scale=color_scale, legend=None),
        tooltip=tooltip,
    )
    layers = [bars]
    ink = ink_color()
    if has_sd:
        layers.append(base.mark_rule(strokeWidth=1.5, opacity=0.65, color=ink).encode(
            x="low:Q", x2="high:Q", tooltip=tooltip))
    text = alt.Text("value:Q", format=value_format)
    layers.append(base.transform_filter("datum.value >= 0").mark_text(
        align="left", baseline="middle", dx=6, fontSize=12, color=ink).encode(x="label_x:Q", text=text, tooltip=tooltip))
    layers.append(base.transform_filter("datum.value < 0").mark_text(
        align="right", baseline="middle", dx=-6, fontSize=12, color=ink).encode(x="label_x:Q", text=text, tooltip=tooltip))
    return alt.layer(*layers).properties(height=max(110, 44 * len(names) + 40))
