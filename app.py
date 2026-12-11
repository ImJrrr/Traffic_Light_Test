import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

# Shared names, colours and chart helpers live next to the other dashboard files.
if str(ROOT / "dashboard") not in sys.path:
    sys.path.insert(0, str(ROOT / "dashboard"))
from ui_common import (  # noqa: E402
    ALGORITHMS,
    METRICS,
    MODEL_ORDER,
    algorithm_colors,
    apply_page_style,
    bar_domain,
    better_hint,
    hbar_chart,
    metric_title,
    model_label,
    theme_type,
)


def read_csv_if_present(path: Path):
    if not path.exists():
        return None, None
    try:
        return pd.read_csv(path), None
    except Exception as exc:
        return None, str(exc)


def load_algorithm_data():
    summaries, episodes, training, issues = {}, {}, {}, []

    for folder, label in ALGORITHMS.items():
        directory = RESULTS_DIR / folder

        summary, error = read_csv_if_present(directory / "summary.csv")
        if error:
            issues.append(f"{label}: summary.csv could not be read: {error}")
        if summary is not None and not summary.empty:
            summary["algorithm"] = label
            summaries[label] = summary

        episode_df, error = read_csv_if_present(directory / "episodes_seed_42.csv")
        if error:
            issues.append(f"{label}: episodes_seed_42.csv could not be read: {error}")
        if episode_df is not None and not episode_df.empty:
            episodes[label] = episode_df

        monitor_file = directory / "training_log_seed_42.monitor.csv"
        qlearning_file = directory / "training_log_seed_42.csv"

        if monitor_file.exists():
            try:
                log = pd.read_csv(monitor_file, comment="#")
                if {"r", "l"}.issubset(log.columns):
                    log = log.copy()
                    log["episode_reward"] = pd.to_numeric(log["r"], errors="coerce")
                    log["episode_length"] = pd.to_numeric(log["l"], errors="coerce")
                    log["environment_steps"] = log["episode_length"].fillna(0).cumsum()
                    training[label] = log.dropna(subset=["episode_reward"])
            except Exception as exc:
                issues.append(f"{label}: Monitor log could not be read: {exc}")
        elif qlearning_file.exists():
            log, error = read_csv_if_present(qlearning_file)
            if error:
                issues.append(f"{label}: Q-Learning log could not be read: {error}")
            elif log is not None and not log.empty:
                if "episode_completed" in log.columns:
                    completed = log["episode_completed"].astype(str).str.lower().isin(["true", "1"])
                    log = log.loc[completed].copy()
                if {"end_training_step", "episode_reward"}.issubset(log.columns):
                    log["environment_steps"] = pd.to_numeric(log["end_training_step"], errors="coerce")
                    log["episode_reward"] = pd.to_numeric(log["episode_reward"], errors="coerce")
                    training[label] = log.dropna(subset=["environment_steps", "episode_reward"])

    return summaries, episodes, training, issues


def to_number(value):
    return pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]


def sticky_segmented(label, options, *, key, format_func=str, help=None):
    """Segmented control that always keeps one option selected (clicking the active one does not clear it)."""
    remembered = st.session_state.get(f"_{key}_last")
    if st.session_state.get(key) not in options:
        st.session_state[key] = remembered if remembered in options else options[0]
    choice = st.segmented_control(label, options, key=key, format_func=format_func, help=help)
    st.session_state[f"_{key}_last"] = choice
    return choice


def tint(hex_color: str, amount: float) -> str:
    """Mix a colour towards the page background (white in light mode, near-black in dark mode)."""
    bg = (23, 22, 20) if theme_type() == "dark" else (255, 255, 255)
    rgb = [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]
    mixed = [round(c + (b - c) * amount) for c, b in zip(rgb, bg)]
    return "#" + "".join(f"{c:02x}" for c in mixed)


# Column labels and number formats for the tables (raw CSV headers stay in the downloads).
NUMBER_FORMATS = {
    "mean_waiting_time": ("Waiting time (s)", "%.2f"),
    "eval_std_waiting_time": ("Waiting time SD (s)", "%.3f"),
    "mean_queue_length": ("Queue (halted veh / lane)", "%.2f"),
    "eval_std_queue_length": ("Queue SD", "%.3f"),
    "mean_throughput": ("Throughput (veh / episode)", "%.1f"),
    "mean_reward": ("Mean reward", "%.2f"),
    "n_steps": ("n_steps", "%d"),
    "batch_size": ("Batch size", "%d"),
    "learning_rate": ("Learning rate", "%.4g"),
    "ent_coef": ("Entropy coef.", "%.3g"),
    "train_time_min": ("Training time (min)", "%.1f"),
    "requested_timesteps": ("Requested timesteps", "%d"),
    "actual_timesteps": ("Actual timesteps", "%d"),
    "episode": ("Episode", "%d"),
    "sumo_seed": ("SUMO seed", "%d"),
    "episode_reward": ("Episode reward", "%.2f"),
    "time_averaged_system_mean_waiting_time": ("Waiting time (s)", "%.2f"),
    "average_halted_vehicles_per_incoming_lane": ("Queue (halted veh / lane)", "%.2f"),
    "arrived_vehicles": ("Arrived vehicles", "%d"),
    "episode_length": ("Episode length (steps)", "%d"),
    "environment_steps": ("Environment steps", "%d"),
    "Training configurations": ("Training configurations", "%d"),
}


def column_config_for(frame: pd.DataFrame, extra=None):
    config = {
        col: st.column_config.NumberColumn(label, format=fmt)
        for col, (label, fmt) in NUMBER_FORMATS.items()
        if col in frame.columns
    }
    config.update(extra or {})
    return config


def partb_view(frame: pd.DataFrame) -> pd.DataFrame:
    """Part B summary with a readable Model column first and rows in the experiment's story order."""
    view = frame.copy()
    view["model_name"] = view["model_name"].astype(str)
    rank = {name: i for i, name in enumerate(MODEL_ORDER)}
    view["_order"] = [rank.get(name, len(rank) + i) for i, name in enumerate(view["model_name"])]
    view = view.sort_values("_order").drop(columns="_order")
    view.insert(0, "Model", view["model_name"].map(model_label))
    return view.rename(columns={"model_name": "Model ID", "test_seeds": "Test seeds"})


def bar_extent(view, metric):
    """Bar ends (value ± SD where available) used to put side-by-side charts on one scale."""
    if view is None or metric not in view.columns:
        return []
    value = pd.to_numeric(view[metric], errors="coerce")
    sd_col = METRICS[metric]["sd"]
    sd = pd.to_numeric(view[sd_col], errors="coerce").fillna(0) if sd_col in view.columns else 0
    return [value - sd, value + sd]


def partb_chart(view: pd.DataFrame, metric: str, colors: dict, domain=None):
    if metric not in view.columns:
        st.info(f"{METRICS[metric]['label']} is not in this file.")
        return
    sd_col = METRICS[metric]["sd"] if METRICS[metric]["sd"] in view.columns else None
    palette = {
        label: colors["Fixed-Time"] if str(model_id).startswith("fixed_time") else colors["PPO"]
        for label, model_id in zip(view["Model"], view["Model ID"])
    }
    chart = hbar_chart(view, name_col="Model", value_col=metric, sd_col=sd_col, color_map=palette,
                       x_title=metric_title(metric), value_format=METRICS[metric]["fmt"],
                       order=view["Model"].tolist(), domain=domain)
    st.altair_chart(chart, width="stretch")


# ---------------------------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------------------------

st.set_page_config(page_title="Traffic RL Dashboard", page_icon="🚦", layout="wide")
apply_page_style()
colors = algorithm_colors()

st.title("🚦 Traffic Reinforcement Learning Dashboard")
st.caption("Offline analysis of saved SUMO experiment outputs. This dashboard does not control a live SUMO simulation.")

summaries, episodes, training_logs, issues = load_algorithm_data()

if issues:
    with st.expander("Data loading warnings", expanded=True):
        for issue in issues:
            st.warning(issue)

if not summaries:
    st.warning("No readable summary.csv files were found. Run an experiment or pull the branch containing its results, then refresh.")
    st.code("streamlit run app.py", language="powershell")
    if st.button("Refresh result files", icon=":material/refresh:"):
        st.rerun()
    st.stop()

comparison_rows = []
for algorithm, frame in summaries.items():
    row = {"Algorithm": algorithm, "Training configurations": len(frame)}
    for metric, spec in METRICS.items():
        for col in (metric, spec["sd"]):
            if col:
                row[col] = pd.to_numeric(frame[col], errors="coerce").mean() if col in frame.columns else float("nan")
    comparison_rows.append(row)

comparison = pd.DataFrame(comparison_rows)
available_algorithms = list(summaries.keys())

# --- Control bar (replaces the old sidebar): algorithm picker on the left, refresh on the right ---
picker_col, refresh_col = st.columns([5, 1], vertical_alignment="bottom")
with picker_col, st.container():   # the inner container lets the options wrap on narrow screens
    selected_algorithm = sticky_segmented(
        "Algorithm", available_algorithms, key="algorithm",
        help="Used by the Overview, Training analysis and Episode details tabs.",
    )
with refresh_col:
    if st.button("Refresh result files", icon=":material/refresh:", width="stretch",
                 help="Re-read the CSV files in results/ (for example after pulling new results)."):
        st.rerun()

overview_tab, comparison_tab, partb_tab, training_tab, episode_tab, simulation_tab, notes_tab = st.tabs(
    ["Overview", "Algorithm comparison", "Part B optimization", "Training analysis", "Episode details", "SUMO simulation", "Metric notes"]
)

with overview_tab:
    st.subheader(f"{selected_algorithm} at a glance")
    st.caption("Values are calculated from each algorithm's summary.csv. Missing algorithms are omitted; no placeholder results are generated.")

    chosen = summaries[selected_algorithm].iloc[0]
    baseline = summaries["Fixed-Time"].iloc[0] if "Fixed-Time" in summaries else None
    card_specs = [
        ("mean_waiting_time", "Waiting time (s)"),
        ("mean_queue_length", "Queue (halted vehicles / lane)"),
        ("mean_throughput", "Throughput (vehicles / episode)"),
        ("mean_reward", "Mean reward"),
    ]
    cards = st.columns(4)
    for col, (metric, label) in zip(cards, card_specs):
        spec = METRICS[metric]
        if metric not in chosen.index or pd.isna(to_number(chosen[metric])):
            col.metric(label, "Not available", border=True)
            continue
        value = to_number(chosen[metric])
        help_text = None
        if spec["sd"] and spec["sd"] in chosen.index:
            sd = to_number(chosen[spec["sd"]])
            help_text = f"Evaluation standard deviation across the five common evaluation episodes (10042-10046): {sd:.3f}"
        elif metric == "mean_reward":
            help_text = "Sum of diff-waiting-time rewards. Not a physical unit; do not rank controllers on it alone."
        delta, delta_color = None, "normal"
        base_value = to_number(baseline[metric]) if baseline is not None and metric in baseline.index else float("nan")
        if spec["better"] and selected_algorithm != "Fixed-Time" and pd.notna(base_value) and base_value != 0:
            delta = f"{(value - base_value) / abs(base_value) * 100:+.1f}% vs Fixed-Time"
            delta_color = "inverse" if spec["better"] == "lower" else "normal"
        col.metric(label, format(value, spec["fmt"]), delta=delta, delta_color=delta_color,
                   help=help_text, border=True)
    if selected_algorithm != "Fixed-Time" and baseline is not None:
        st.caption("Percentages compare with the Fixed-Time baseline on the same evaluation seeds; green means better.")

    st.markdown("#### Result files detected")
    file_status = []
    for folder, label in ALGORITHMS.items():
        directory = RESULTS_DIR / folder
        file_status.append({
            "Algorithm": label,
            "Summary": (directory / "summary.csv").exists(),
            "5-episode details": (directory / "episodes_seed_42.csv").exists(),
            "Training log": (directory / "training_log_seed_42.monitor.csv").exists()
                or (directory / "training_log_seed_42.csv").exists(),
            "Saved model / Q-table": (directory / "trained_model_seed_42.zip").exists()
                or any(directory.glob("q_table_seed_42.*")),
        })
    st.dataframe(pd.DataFrame(file_status), width="stretch", hide_index=True)

with comparison_tab:
    st.subheader("Part A operational metric comparison")
    st.caption("Lower waiting time and queue are generally preferable; higher throughput is preferable when demand and episode duration are identical.")
    metric_choice = sticky_segmented("Metric to compare", list(METRICS), key="comparison_metric",
                                     format_func=lambda m: METRICS[m]["label"])
    sd_col = METRICS[metric_choice]["sd"]
    ranked = comparison.dropna(subset=[metric_choice])
    if ranked.empty:
        st.info("This metric is not available in the uploaded summary files.")
    else:
        # Best first: ascending when lower is better, descending otherwise.
        ranked = ranked.sort_values(metric_choice, ascending=METRICS[metric_choice]["better"] == "lower")
        chart = hbar_chart(ranked, name_col="Algorithm", value_col=metric_choice,
                           sd_col=sd_col if sd_col in ranked.columns else None, color_map=colors,
                           x_title=metric_title(metric_choice), value_format=METRICS[metric_choice]["fmt"],
                           order=ranked["Algorithm"].tolist())
        st.altair_chart(chart, width="stretch")
        whisker = " Whiskers show ±1 evaluation SD across the five evaluation episodes." if sd_col else ""
        ordering = " Sorted best first." if METRICS[metric_choice]["better"] else " Sorted by value."
        st.caption(f"{better_hint(metric_choice)}{ordering}{whisker}")
    st.markdown("#### Full comparison table")
    ordered = comparison.set_index("Algorithm").reindex([a for a in ALGORITHMS.values() if a in summaries]).reset_index()
    st.dataframe(ordered, width="stretch", hide_index=True, column_config=column_config_for(ordered))

with partb_tab:
    st.subheader("Part B: PPO refinement and hard-voting ensemble")
    st.caption(
        "Common evaluation seeds 10042-10046 were used for the Part A shortlist and for every Part B selection decision. "
        "Seeds 20042-20046 were never used for training or selection, so they act as an independent final check. "
        "Both use one training seed (42)."
    )
    partb_df, partb_err = read_csv_if_present(RESULTS_DIR / "PPO_PartB" / "part_b_summary.csv")
    test_df, test_err = read_csv_if_present(RESULTS_DIR / "PPO_PartB" / "independent_test_summary_20042_20046.csv")
    for err in (partb_err, test_err):
        if err:
            st.warning(f"Part B file could not be read: {err}")

    partb_metric = sticky_segmented("Metric", ["mean_waiting_time", "mean_queue_length", "mean_throughput"],
                                    key="partb_metric", format_func=lambda m: METRICS[m]["label"])
    st.caption(f"{better_hint(partb_metric)} Whiskers, where shown, are ±1 evaluation SD across five episodes.")

    partb_view_df = partb_view(partb_df) if partb_df is not None and not partb_df.empty else None
    test_view_df = partb_view(test_df) if test_df is not None and not test_df.empty else None

    # One x-scale for both charts so bar lengths can be compared across them.
    extents = bar_extent(partb_view_df, partb_metric) + bar_extent(test_view_df, partb_metric)
    shared_domain = bar_domain(*extents) if extents else None

    common_col, test_col = st.columns(2, gap="large")
    with common_col:
        st.markdown("#### Common evaluation seeds (10042-10046)")
        if partb_view_df is None:
            st.info("results/PPO_PartB/part_b_summary.csv was not found.")
        else:
            partb_chart(partb_view_df, partb_metric, colors, shared_domain)
    with test_col:
        st.markdown("#### Independent test seeds (20042-20046)")
        if test_view_df is None:
            st.info("results/PPO_PartB/independent_test_summary_20042_20046.csv was not found. Run evaluate_independent_seeds.py.")
        else:
            partb_chart(test_view_df, partb_metric, colors, shared_domain)

    if partb_view_df is not None:
        st.markdown("#### Common evaluation seeds: full table")
        st.dataframe(partb_view_df, width="stretch", hide_index=True, alt="Part B summary on common evaluation seeds",
                     column_config=column_config_for(partb_view_df))
        if {"requested_timesteps", "actual_timesteps"}.issubset(partb_view_df.columns):
            st.caption("requested_timesteps is the budget passed to PPO.learn(); actual_timesteps is the number of steps in whole PPO rollouts that were completed (n_steps=720 gives 143 rollouts = 102,960 steps).")
    if test_view_df is not None:
        st.markdown("#### Independent test seeds: full table")
        st.dataframe(test_view_df, width="stretch", hide_index=True, alt="Part B summary on independent test seeds",
                     column_config=column_config_for(test_view_df))

with training_tab:
    st.subheader(f"Training progress: {selected_algorithm}")
    log = training_logs.get(selected_algorithm)
    if log is None or log.empty:
        st.info("No training log was found for this algorithm. Fixed-Time has no training stage, so a training curve is not applicable.")
    else:
        curve = log[["environment_steps", "episode_reward"]].dropna().sort_values("environment_steps").copy()
        curve["moving_average_10_episodes"] = curve["episode_reward"].rolling(window=10, min_periods=1).mean()
        series_names = {"episode_reward": "Episode reward", "moving_average_10_episodes": "10-episode moving average"}
        long = curve.melt(id_vars="environment_steps", value_vars=list(series_names),
                          var_name="series", value_name="reward")
        long["series"] = long["series"].map(series_names)
        base_color = colors.get(selected_algorithm, "#257de0")
        series_scale = alt.Scale(domain=list(series_names.values()), range=[tint(base_color, 0.55), base_color])
        hover = alt.selection_point(fields=["environment_steps"], nearest=True, on="pointerover",
                                    empty=False, clear="pointerout")
        lines = alt.Chart(long).mark_line().encode(
            x=alt.X("environment_steps:Q", title="Environment steps", axis=alt.Axis(format="~s")),
            y=alt.Y("reward:Q", title="Episode reward"),
            color=alt.Color("series:N", scale=series_scale, title=None, legend=alt.Legend(orient="top")),
            strokeWidth=alt.StrokeWidth("series:N", scale=alt.Scale(domain=list(series_names.values()), range=[1.25, 2.5]),
                                        legend=None),
        )
        rule = alt.Chart(curve).mark_rule(color="#999999").encode(
            x="environment_steps:Q",
            opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
            tooltip=[alt.Tooltip("environment_steps:Q", title="Environment steps", format=","),
                     alt.Tooltip("episode_reward:Q", title="Episode reward", format=".2f"),
                     alt.Tooltip("moving_average_10_episodes:Q", title="10-episode moving average", format=".2f")],
        ).add_params(hover)
        points = alt.Chart(long).mark_point(filled=True, size=50, opacity=1).encode(
            x="environment_steps:Q", y="reward:Q",
            color=alt.Color("series:N", scale=series_scale, legend=None),
        ).transform_filter(hover)
        st.altair_chart((lines + rule + points).properties(height=360), width="stretch")
        st.caption("The moving average is a visual smoothing aid, not a separate evaluation metric. Incomplete Q-Learning episodes are excluded.")
        with st.expander("Last 20 training episodes"):
            st.dataframe(log.tail(20), width="stretch", hide_index=True, column_config=column_config_for(log))

with episode_tab:
    st.subheader(f"Evaluation episodes: {selected_algorithm}")
    episode_df = episodes.get(selected_algorithm)
    if episode_df is None or episode_df.empty:
        st.info("No episode-level evaluation CSV was found for this algorithm.")
    else:
        st.dataframe(episode_df, width="stretch", hide_index=True, column_config=column_config_for(episode_df))
        st.download_button(
            "Download this episode CSV",
            data=episode_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_algorithm.lower()}_episodes.csv",
            mime="text/csv",
            icon=":material/download:",
        )

with simulation_tab:
    st.subheader("SUMO simulation demonstration")
    st.caption("Display an authentic SUMO-GUI recording, GIF, or screenshot. This page does not launch or control SUMO. "
               "For an animated replay of the saved evaluation episode, open **Intersection replay** in the top bar.")
    uploaded_media = st.file_uploader(
        "Upload a SUMO screen recording (MP4/MOV) or screenshot (PNG/JPG)",
        type=["mp4", "mov", "m4v", "png", "jpg", "jpeg"],
        key="sumo_demo_upload",
    )
    if uploaded_media is not None:
        suffix = Path(uploaded_media.name).suffix.lower()
        if suffix in [".mp4", ".mov", ".m4v"]:
            st.video(uploaded_media)
        else:
            st.image(uploaded_media, caption="Uploaded SUMO simulation screenshot", width="stretch")
    else:
        media_dir = ROOT / "assets"
        video_path = media_dir / "sumo_demo.mp4"
        gif_path = media_dir / "sumo_demo.gif"
        image_path = media_dir / "sumo_demo.png"
        if video_path.exists():
            st.video(str(video_path))
        elif gif_path.exists():
            st.image(str(gif_path), caption="SUMO simulation recording", width="stretch")
        elif image_path.exists():
            st.image(str(image_path), caption="SUMO simulation screenshot", width="stretch")
        else:
            st.info("No SUMO demo media is stored yet. Upload a genuine recording or screenshot above, or add assets/sumo_demo.mp4, assets/sumo_demo.gif, or assets/sumo_demo.png.")
    st.markdown(
        """
        **Recommended demonstration:** record the actual SUMO-GUI while running a saved controller and show the same run's algorithm name and evaluation seed in your presentation.

        A live, interactive SUMO window embedded inside this page is a separate integration project. It requires starting SUMO in a controlled process, connecting through TraCI, managing simulation lifecycle and streaming rendered frames. Do not describe this offline media viewer as live control.
        """
    )

with notes_tab:
    st.subheader("How to interpret the dashboard")
    st.markdown(
        """
        - **Waiting time:** time-averaged system mean waiting time returned by SUMO-RL during the episode.
        - **Queue:** time-averaged halted vehicles on controlled incoming lanes divided by the number of controlled incoming lanes. Unit: vehicles per incoming lane.
        - **Throughput:** arrived vehicles per episode, counted after each actual SUMO simulation step.
        - **Reward:** sum of the environment's diff-waiting-time rewards. It is not measured in seconds or vehicles and should not be used alone to rank operational performance.
        - **Common evaluation seeds (10042-10046):** used for Part A and for Part B model comparison and ensemble tie-breaker selection. They are not an untouched test set.
        - **Independent test seeds (20042-20046):** never used for training or selection; used once after Part B choices were fixed.
        - **Evaluation standard deviation:** the current protocol uses one training seed and five evaluation episodes. The displayed evaluation SD describes variation across those five episodes, not independent training runs.
        - **Fixed-Time:** this controller has no training phase; a training-curve panel is not applicable.
        - **Part B model names:** charts show readable names; the full tables keep the original identifier (for example `cfg2_nsteps720_ent001`) in the *Model ID* column.
        """
    )
    st.info("The dashboard reads existing CSV files. It does not start training, change model parameters, or launch/control SUMO.")

st.divider()
st.caption("BMDS2114 · Traffic Light Problem · Data source: results/<algorithm>/summary.csv and episodes_seed_42.csv")
