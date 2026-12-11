from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

ALGORITHMS = {
    "Fixed_Time": "Fixed-Time",
    "Q_Learning": "Q-Learning",
    "DQN": "DQN",
    "A2C": "A2C",
    "PPO": "PPO",
}

METRIC_COLUMNS = {
    "Waiting time (s)": ("mean_waiting_time", "eval_std_waiting_time"),
    "Queue (halted vehicles / incoming lane)": ("mean_queue_length", "eval_std_queue_length"),
    "Throughput (arrived vehicles / episode)": ("mean_throughput", None),
    "Mean episode reward": ("mean_reward", None),
}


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


st.set_page_config(page_title="Traffic RL Dashboard", page_icon="🚦", layout="wide")
st.title("🚦 Traffic Reinforcement Learning Dashboard")
st.caption("Offline analysis of saved SUMO experiment outputs. This dashboard does not control a live SUMO simulation.")

if st.sidebar.button("Refresh result files"):
    st.rerun()

summaries, episodes, training_logs, issues = load_algorithm_data()

if issues:
    with st.expander("Data loading warnings", expanded=True):
        for issue in issues:
            st.warning(issue)

if not summaries:
    st.warning("No readable summary.csv files were found. Run an experiment or pull the branch containing its results, then refresh.")
    st.code("streamlit run app.py", language="powershell")
    st.stop()

summary_rows = []
for algorithm, frame in summaries.items():
    row = {"Algorithm": algorithm, "Training configurations": len(frame)}
    for label, (mean_col, std_col) in METRIC_COLUMNS.items():
        row[label] = pd.to_numeric(frame[mean_col], errors="coerce").mean() if mean_col in frame.columns else float("nan")
        if std_col and std_col in frame.columns:
            row[label + " evaluation SD"] = pd.to_numeric(frame[std_col], errors="coerce").mean()
    summary_rows.append(row)

comparison = pd.DataFrame(summary_rows).sort_values("Algorithm")
available_algorithms = list(summaries.keys())

st.sidebar.header("Explore")
selected_algorithm = st.sidebar.selectbox("Algorithm", available_algorithms)

overview_tab, comparison_tab, partb_tab, training_tab, episode_tab, simulation_tab, notes_tab = st.tabs(
    ["Overview", "Algorithm comparison", "Part B optimization", "Training analysis", "Episode details", "SUMO simulation", "Metric notes"]
)

with overview_tab:
    st.subheader("Current results available in this repository branch")
    st.caption("Values are calculated from each algorithm's summary.csv. Missing algorithms are omitted; no placeholder results are generated.")

    chosen = summaries[selected_algorithm].iloc[0]
    metric_specs = [
        ("Waiting time", "mean_waiting_time", "eval_std_waiting_time", "s"),
        ("Queue per incoming lane", "mean_queue_length", "eval_std_queue_length", "vehicles/lane"),
        ("Throughput", "mean_throughput", None, "vehicles/episode"),
        ("Mean reward", "mean_reward", None, "reward units"),
    ]
    cards = st.columns(4)
    for col, (label, mean_col, std_col, unit) in zip(cards, metric_specs):
        if mean_col in chosen.index:
            value = pd.to_numeric(pd.Series([chosen[mean_col]]), errors="coerce").iloc[0]
            help_text = None
            if std_col and std_col in chosen.index:
                sd = pd.to_numeric(pd.Series([chosen[std_col]]), errors="coerce").iloc[0]
                help_text = f"Evaluation standard deviation across the five common evaluation episodes (10042-10046): {sd:.3f}"
            col.metric(label, f"{value:,.2f} {unit}", help=help_text)
        else:
            col.metric(label, "Not available")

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
    metric_choice = st.selectbox("Metric to compare", list(METRIC_COLUMNS.keys()), key="comparison_metric")
    value_col, _ = METRIC_COLUMNS[metric_choice]
    if value_col not in comparison.columns or comparison[value_col].notna().sum() == 0:
        st.info("This metric is not available in the uploaded summary files.")
    else:
        chart_data = comparison[["Algorithm", value_col]].dropna().set_index("Algorithm")
        st.bar_chart(chart_data, width="stretch")
        st.dataframe(
            comparison[["Algorithm", "Training configurations", value_col]].sort_values(value_col),
            width="stretch",
            hide_index=True,
        )
    st.markdown("#### Full comparison table")
    st.dataframe(comparison, width="stretch", hide_index=True)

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

    partb_metric = st.segmented_control(
        "Metric",
        ["mean_waiting_time", "mean_queue_length", "mean_throughput"],
        default="mean_waiting_time",
        key="partb_metric",
    ) or "mean_waiting_time"

    st.markdown("#### Common evaluation seeds (10042-10046)")
    if partb_df is None or partb_df.empty:
        st.info("results/PPO_PartB/part_b_summary.csv was not found.")
    else:
        st.bar_chart(partb_df.set_index("model_name")[[partb_metric]], alt=f"Part B {partb_metric} on common evaluation seeds")
        st.dataframe(partb_df, width="stretch", hide_index=True, alt="Part B summary on common evaluation seeds")
        if {"requested_timesteps", "actual_timesteps"}.issubset(partb_df.columns):
            st.caption("requested_timesteps is the budget passed to PPO.learn(); actual_timesteps is the number of steps in whole PPO rollouts that were completed (n_steps=720 gives 143 rollouts = 102,960 steps).")

    st.markdown("#### Independent test seeds (20042-20046)")
    if test_df is None or test_df.empty:
        st.info("results/PPO_PartB/independent_test_summary_20042_20046.csv was not found. Run evaluate_independent_seeds.py.")
    else:
        st.bar_chart(test_df.set_index("model_name")[[partb_metric]], alt=f"Part B {partb_metric} on independent test seeds")
        st.dataframe(test_df, width="stretch", hide_index=True, alt="Part B summary on independent test seeds")

with training_tab:
    st.subheader(f"Training progress — {selected_algorithm}")
    log = training_logs.get(selected_algorithm)
    if log is None or log.empty:
        st.info("No training log was found for this algorithm. Fixed-Time has no training stage, so a training curve is not applicable.")
    else:
        curve = log[["environment_steps", "episode_reward"]].dropna().sort_values("environment_steps").copy()
        curve["moving_average_10_episodes"] = curve["episode_reward"].rolling(window=10, min_periods=1).mean()
        st.line_chart(curve.set_index("environment_steps")[["episode_reward", "moving_average_10_episodes"]], width="stretch")
        st.caption("The moving average is a visual smoothing aid, not a separate evaluation metric. Incomplete Q-Learning episodes are excluded.")
        st.dataframe(log.tail(20), width="stretch", hide_index=True)

with episode_tab:
    st.subheader(f"Evaluation episodes — {selected_algorithm}")
    episode_df = episodes.get(selected_algorithm)
    if episode_df is None or episode_df.empty:
        st.info("No episode-level evaluation CSV was found for this algorithm.")
    else:
        st.dataframe(episode_df, width="stretch", hide_index=True)
        st.download_button(
            "Download this episode CSV",
            data=episode_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_algorithm.lower()}_episodes.csv",
            mime="text/csv",
        )

with simulation_tab:
    st.subheader("SUMO simulation demonstration")
    st.caption("Display an authentic SUMO-GUI recording, GIF, or screenshot. This page does not launch or control SUMO.")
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
        """
    )
    st.info("The dashboard reads existing CSV files. It does not start training, change model parameters, or launch/control SUMO.")

st.divider()
st.caption("BMDS2114 · Traffic Light Problem · Data source: results/<algorithm>/summary.csv and episodes_seed_42.csv")
