# Project Overview and Proposed Workflow

> **Purpose of this document:** This is a team discussion document. It explains the current project direction and how the planned work maps to the BMDS2114 assignment. Team members should review the scope and the open decisions at the end before we treat this as the agreed plan. It is not a final report or a claim that every proposed experiment has been completed.

## 1. Project idea

**Working title:** Adaptive Traffic Signal Control Using Reinforcement Learning in a SUMO Simulation Environment

The project investigates whether reinforcement-learning (RL) agents can manage traffic lights more effectively than a traditional fixed-time controller at a simulated four-way intersection.

A fixed-time controller follows a pre-defined signal schedule. It does not adapt its decisions to changing queues. In contrast, an RL agent observes the simulated traffic state, selects a legal signal-control action, receives a reward based on the environment feedback, and learns a policy through repeated interaction.

**Problem scope:** one isolated four-way signalized intersection in SUMO. This is a controlled simulation study, not a deployment on a real road network.

**Main research question:**

> Under the same SUMO environment and evaluation conditions, how do different RL approaches compare with a fixed-time traffic-signal controller, and can the most promising RL approach be improved through model tuning and further testing?

## 2. Overall system concept

The intended system has four main layers:

1. **Traffic simulation — SUMO:** simulates vehicles, road lanes, traffic demand, queues and traffic-light phases.
2. **RL environment interface — SUMO-RL / Gymnasium:** exposes observations and legal actions to the learning algorithms, advances the simulation and returns rewards.
3. **Learning and control — Python:** trains or runs the selected controller (Q-Learning, DQN, A2C or PPO). A separate Fixed-Time controller provides a non-learning reference.
4. **Evaluation and presentation — Python analysis, with a possible Streamlit interface:** stores results, compares metrics and presents the system behaviour and experimental findings.

Conceptual flow:

```text
Traffic demand + SUMO road network
                |
                v
       SUMO traffic simulation
                |
                v
     SUMO-RL / Gymnasium interface
       Observation + legal actions
                |
                v
     Traffic signal control algorithm
       |                    |
       |                    +--> Fixed-Time reference
       |
       +--> Q-Learning / DQN / A2C / PPO
                |
                v
       Signal action applied to SUMO
                |
                v
       New traffic state + reward
                |
                +------> repeat during the episode
                |
                v
       Evaluation metrics and saved results
                |
                v
       Comparison, tuning and prototype
```

The Fixed-Time controller does not learn from rewards. The four RL methods do. Therefore, Fixed-Time is the reference baseline, while the four learning methods are the candidate RL approaches.

## 3. Part A — Identify and compare promising models

**Assignment connection:** Part A asks us to train different suitable learning approaches, evaluate and compare their performance, analyse patterns and inefficiencies, and shortlist promising models or strategies.

### 3.1 Controllers in the current project

| Controller | Role | Main idea |
|---|---|---|
| Fixed-Time | Non-learning baseline | Uses a pre-defined traffic-light schedule. |
| Tabular Q-Learning | RL candidate 1 | Learns action values in a discrete state table. |
| DQN | RL candidate 2 | Uses a neural network to estimate action values. |
| A2C | RL candidate 3 | Uses an Actor-Critic policy-learning approach. |
| PPO | RL candidate 4 | Uses a policy-optimization approach with constrained update steps. |

This gives us **four RL approaches plus one traditional reference controller**. We should explain why these methods are suitable and what their limitations are in the Related Work and Methodology sections.

### 3.2 Fair comparison protocol

To make the comparison meaningful, all controllers should use the same:

- SUMO road network and traffic-route configuration;
- simulation duration and traffic-light timing constraints;
- evaluation traffic scenarios and SUMO seeds;
- metric definitions and result-aggregation method.

The current shared Part A configuration is:

| Setting | Current project configuration |
|---|---:|
| Python | 3.12 |
| SUMO-RL | 1.4.5 |
| Gymnasium | 0.29.1 |
| Stable-Baselines3 | 2.9.2 |
| RL training seed | 42 |
| Training budget per RL algorithm | 102,400 environment steps |
| Evaluation episodes per controller | 5 |
| Evaluation SUMO seeds | 10042–10046 |
| Episode duration | 3,600 simulated seconds |
| SUMO-RL decision interval | 5 seconds |
| Reward function | `diff-waiting-time` |

**Recorded SUMO-version limitation:** The SUMO executable version was not pinned as a shared dependency for every run. The current DQN run record reports SUMO 1.29.0, while the PPO run record reports SUMO 1.28.0. The Fixed-Time, Q-Learning and A2C run records do not capture their SUMO executable version. Do not describe all five results as having used one identical SUMO version. The network, route file, episode duration, decision timing, evaluation seeds and metric definitions are aligned in the shared experiment setup, but the unstandardized simulator version remains a limitation when interpreting cross-algorithm differences.

Fixed-Time has no training phase; seed 42 is only used as its evaluation configuration reference. Q-Learning is a custom implementation. DQN, A2C and PPO use the pinned Stable-Baselines3 implementation and the shared Part A configuration documented in `configs/experiment_config.md`.

### 3.3 Metrics for comparison

| Metric | Preferred direction | What it tells us |
|---|---|---|
| Time-averaged system mean waiting time | Lower | How much waiting accumulates in the simulated system. |
| Time-averaged halted vehicles per controlled incoming lane (queue metric) | Lower | How much traffic is queued at the intersection. |
| Arrived vehicles per episode (throughput) | Higher | How many vehicles complete their trips within the same simulation horizon. |
| Mean episode reward | Interpret with reward definition | How the controller performs under the environment's reward function; it is not a physical unit. |
| Runtime / training cost (additional analysis) | Lower, where practical | Computational cost and feasibility. |

We should not declare a winner using only one metric. For example, a controller may reduce waiting time but create a larger queue or require substantially more training time. The team should consider the overall trade-off and explain why the selected approach is promising.

**Important limitation:** the current protocol trains one policy per RL algorithm using one training seed, then evaluates that policy on five held-out traffic scenarios. Variation across those five evaluation episodes is not the same as variation across five independent training runs. The report must disclose this limitation and must not describe the current setup as multi-seed training robustness.

## 4. Part B — Refine and test the selected model/system

**Assignment connection:** Part B asks us to improve model settings, consider combining models, test reliability under different conditions, and improve efficiency and automation. The rubric also assesses model optimization, whether the implemented system follows the proposed design, and the quality of performance analysis.

### 4.1 Select a model for refinement

After Part A results are available, compare the RL candidates using waiting time, queue, throughput, result variability, model complexity and runtime. Select the most promising candidate for Part B.

The selection should be based on the actual results and the team's reasoning. **The winner has not been predetermined.** Do not assume that a previous tuned DQN or A2C candidate is automatically the Part A winner.

### 4.2 Tune the selected model

Run controlled experiments on the selected model. Possible parameters depend on the algorithm and may include learning rate, network size, rollout/batch settings, exploration schedule or other algorithm-specific settings.

Proposed procedure:

1. Preserve the Part A model and results as the baseline.
2. Define a small set of justified parameter experiments.
3. Change one parameter, or one clearly documented group of related parameters, at a time.
4. Record the configuration, training cost and evaluation results for every trial.
5. Select the best validated configuration rather than the best-looking single episode.
6. Compare the tuned model with its Part A baseline using the same evaluation seeds and metric definitions.

Automated or semi-automated parameter search can be considered if time and computing resources permit. It is better to run a smaller, well-documented experiment than a large search whose results cannot be verified.

### 4.3 Test reliability under different traffic conditions

A useful extension is to evaluate the selected/tuned controller on traffic conditions that differ from the original Part A evaluation scenario. Candidate scenarios for team discussion:

- the current traffic-demand configuration;
- more heavily loaded traffic;
- asymmetric traffic demand between approaches;
- a peak or sudden-demand-increase scenario, if we create and validate a suitable SUMO route configuration.

For a genuine generalization test, train the model on the training configuration and evaluate it on the new scenario **without retraining**. Compare it with the Part A baseline under the same new scenario where possible.

This test is implemented in `evaluate_traffic_scenarios.py` (see section 8 for the results). Its surge scenario is a real within-episode peak: every flow runs at 1.5× from minute 20 to minute 40.

Do not label a scenario as a rush-hour surge unless the SUMO route file actually implements that demand pattern. In the current route file, the first flow block has `begin=0` and `end=100000` seconds, while each episode runs for only 3,600 seconds. Therefore, only that first block is active during the evaluated episode; its route-specific `vehsPerHour` values differ, creating asymmetric demand, but the one-hour episode does not experience the later flow-rate blocks. Do not describe the current one-hour evaluation as a within-episode rush-hour surge or Gaussian demand profile. A changed traffic scenario is a new experiment and its configuration/seeds must be recorded.

### 4.4 Actual PPO Part B experiments and current findings

The implemented `tune_ppo_part_b.py` uses the Part A PPO default as a reference and trains two additional configurations:

| Configuration | n_steps | batch_size | learning_rate | ent_coef |
|---|---:|---:|---:|---:|
| Part A default PPO | 2048 | 64 | 3e-4 | 0.00 |
| cfg1_nsteps720 | 720 | 90 | 3e-4 | 0.00 |
| cfg2_nsteps720_ent001 | 720 | 90 | 3e-4 | 0.01 |

The script requests the shared 102,400-step training budget (`n_steps=720` completes 143 whole SB3 rollouts = `102,960` actual steps, +0.55% overshoot) and evaluates on the same five common evaluation SUMO seeds (`10042–10046`). Moving from Part A default to `cfg1` changes both `n_steps` and `batch_size`; only `cfg1` versus `cfg2` isolates `ent_coef` (an optional single-factor control `cfg0_nsteps720_batch64` can be run via `python tune_ppo_part_b.py --include-cfg0`). For post-selection generalization checks on unseen seeds (`20042–20046`), run `python evaluate_independent_seeds.py`. Report figures are generated reproducibly by `python generate_report_figures.py` into `docs/figures/`.

| Configuration | Mean wait (s) | SD (s) | Mean queue (veh/lane) | Queue SD | Throughput |
|---|---:|---:|---:|---:|---:|
| Part A default PPO | 10.5017 | 0.1555 | 6.2589 | 0.0239 | 2736.6 |
| cfg1_nsteps720 | 12.6705 | 0.1622 | 6.6154 | 0.0441 | 2862.4 |
| cfg2_nsteps720_ent001 | 11.0932 | 0.1554 | 6.3259 | 0.0473 | 2728.6 |
| Hard-voting ensemble | 10.3702 | 0.1713 | 6.2808 | 0.0362 | 2696.2 |

Neither single tuned configuration reduced mean waiting time relative to the Part A default. The ensemble had the lowest waiting-time mean by a small margin, but throughput was lower and mean queue was slightly higher than the default. This is a trade-off from one training seed and five evaluation scenarios, not proof of generalization or a robust universal improvement.

### 4.5 Consider further model combination and system efficiency

The assignment asks us to consider combining models. We should first complete and analyse the single-model comparison. If time and technical feasibility allow, we can then investigate a justified combination or hybrid strategy. This is an extension to evaluate, not a result to claim in advance.

We can also improve repeatability by automating evaluation, metric export, result aggregation and plotting. This directly supports reliable comparisons and reduces manual work.

## 5. Proposed end-to-end workflow

| Stage | Work | Expected output / checkpoint |
|---|---|---|
| 1. Define the problem | Explain the traffic-control problem, objectives, scope and research questions. | Agreed project scope and objectives. |
| 2. Build the simulation | Configure the SUMO intersection, routes, traffic demand and SUMO-RL/Gymnasium interface. | Reproducible environment and documented state/action/reward design. |
| 3. Establish the reference | Run the Fixed-Time controller. | Episode-level metrics and summary results. |
| 4. Implement Part A candidates | Train and evaluate Q-Learning, DQN, A2C and PPO. | Saved models/Q-table, logs and evaluation CSVs. |
| 5. Compare Part A | Analyse waiting time, queue, throughput, reward, variability and runtime. | Comparison tables/plots and a justified shortlist. |
| 6. Perform Part B refinement | Tune the selected candidate and record each experiment. | Tuned model and experiment records. |
| 7. Test generalization | Evaluate on new traffic-demand scenarios without retraining. | Robustness comparison and failure-case analysis. |
| 8. Build the presentation prototype | Present the simulation, controller choices and actual evaluation results. | Working demonstration/dashboard, subject to team agreement. |
| 9. Final evaluation and report | Connect findings to objectives, discuss limitations and future work. | Final report, source code and demonstration materials. |

## 6. Proposed Streamlit prototype (subject to team agreement)

A Streamlit dashboard is a proposed way to present the results and make the prototype easier to demonstrate. It is **not stated as a mandatory technology in the Part A/Part B requirements**, so we should only commit to it after agreeing that the core experiments are complete and the integration is feasible.

A realistic first version could include:

- a project overview and explanation of the SUMO intersection;
- selection of Fixed-Time, Q-Learning, DQN, A2C or PPO for result inspection;
- comparison charts for waiting time, queue length, throughput and reward;
- Part A baseline versus Part B tuned-model comparison;
- traffic-scenario selection and robustness-test results;
- a clear display of the model/configuration and evaluation seeds used.

A live SUMO-GUI or animated simulation connected to the selected trained policy would make the demonstration stronger, but it may require additional integration work. Treat live control/animation as an optional extension until it has been tested. The dashboard must display actual experiment outputs and must not invent or simulate performance results.

## 7. How this maps to the report

The following structure is a practical way to connect the project work to the report template:

| Report section | Project content |
|---|---|
| Abstract / Executive Summary | Problem, SUMO environment, controllers, main measured findings and final outcome. Write after results are available. |
| 1. Introduction and Problem Statement | Traffic congestion context, specific intersection-control problem, research gap, objectives and scope. |
| 2. Background and Related Work | Fixed-time/traffic-responsive control, RL for traffic signals, and critical comparison of Q-Learning, DQN, A2C and PPO. |
| 3. Environment and Exploratory Analysis | SUMO network, route/demand configuration, intersection characteristics and observed traffic behaviour. |
| 4. Methodology and System Design | SUMO–SUMO-RL–Gymnasium–Python flow, state/action/reward design, training and evaluation protocol, metrics. |
| 5. Part A — Promising Models | Candidate justification, baseline settings, comparison results, error/inefficiency analysis and shortlist. |
| 6. Part B — Model/System Refinement | Tuning experiments, any model-combination experiment, new-scenario reliability tests and efficiency improvements. |
| 7. Results, Evaluation and Discussion | Integrated Part A/Part B tables and charts, interpretation, trade-offs, generalization and limitations. |
| 8. Conclusion and Future Work | Objective-by-objective outcome, best validated approach, limitations and realistic next steps. |
| References / Appendices | Properly cited papers, libraries, SUMO files, configuration tables, additional plots and relevant code evidence. |

The report should be based on the team's actual implementation and measured outputs. Do not copy unverified claims, assumed performance gains or outdated parameter values from an earlier draft. In particular, ensure that traffic-demand descriptions match the route files actually used, and that the reported training budget and evaluation protocol match the current shared configuration.

## 8. Current project status

The repository contains the shared SUMO-RL environment, the Fixed-Time and four RL experiment scripts, the shared Part A configuration, result folders and per-algorithm run instructions. Part A result files are present for Fixed-Time, Q-Learning, DQN, A2C and PPO on the working branch.

The current Part B implementation contains two PPO configurations and a hard-voting ensemble evaluated on the same five SUMO seeds. It does not implement a 20,000-step proxy-screening stage or a 1e-4 learning-rate experiment.

An unseen-demand generalization test is implemented in `evaluate_traffic_scenarios.py` (no retraining, SUMO seeds 20042–20046). Mean waiting time in seconds:

| Controller | Training demand | Rush-hour surge | North–South heavy | Off-peak |
|---|---:|---:|---:|---:|
| Fixed-Time 30 s | 28.07 | 27.79 | 28.02 | 14.48 |
| PPO Part A default | 10.41 | 10.39 | 30.82 | 21.16 |
| PPO cfg1 | 12.61 | 12.86 | 81.19 | 21.75 |
| PPO cfg2 | 10.99 | 11.68 | 78.50 | 21.06 |
| PPO ensemble | 10.51 | 10.32 | 33.64 | 19.96 |

PPO keeps its advantage through the surge, but loses to Fixed-Time when the busy road is swapped or traffic is halved. With the roads swapped it starves the now-quiet East–West road (14.8 halted vehicles per lane). Off-peak, it holds the North–South left-turn phase for 43% of the hour. The training-demand row reproduces `independent_test_summary_20042_20046.csv` exactly. Waiting time counts only vehicles inside the network; `waiting_to_enter_at_end` in the summary shows the vehicles still queued outside (for example 712 for Fixed-Time and 383 for PPO at the training demand). The Streamlit dashboard remains a separate draft PR and has not been runtime-validated; it is an offline results/media viewer, not a live SUMO controller.

Current Part A summary metrics (means and evaluation-episode SDs) are:

| Controller | Mean waiting time (s) | Eval SD (s) | Mean queue (veh/lane) | Queue SD | Throughput (arrivals/episode) |
|---|---:|---:|---:|---:|---:|
| Fixed-Time | 28.0608 | 0.0506 | 7.3272 | 0.0079 | 2409.4 |
| Q-Learning | 12.1796 | 0.3258 | 7.7605 | 0.1648 | 2569.8 |
| DQN | 11.8868 | 0.2422 | 8.2420 | 0.0429 | 2487.2 |
| A2C | 13.6279 | 0.1201 | 7.4347 | 0.0787 | 2778.2 |
| PPO | 10.5017 | 0.1555 | 6.2589 | 0.0239 | 2736.6 |

The SD values describe the five evaluation episodes for one trained policy (one training seed per RL algorithm), not variation across independent training runs. Queue is time-averaged halted vehicles per controlled incoming lane.

See:
- [Shared experiment configuration](../configs/experiment_config.md)
- [Results upload checklist](RESULTS_CHECKLIST.md)
- [DQN run guide](../results/DQN/README.md)
- [A2C run guide](../results/A2C/README.md)
- [PPO run guide](../results/PPO/README.md)

## 9. Team review — decisions to agree on

Please review and discuss these points before we lock the project direction:

- [ ] **Project scope:** Are we all agreeing on one isolated four-way SUMO intersection as the project scope?
- [ ] **Part A candidates:** Are we agreeing on Fixed-Time as the reference baseline plus Q-Learning, DQN, A2C and PPO as the four RL candidates?
- [ ] **Evaluation metrics:** Are waiting time, queue length and throughput the main comparison metrics, with reward and runtime as supporting metrics?
- [ ] **Part B selection:** Should we refine one best-performing RL candidate, selected only after the full Part A comparison?
- [ ] **Part B experiments:** Which parameter-tuning approach and which additional traffic scenarios can we realistically implement and evaluate?
- [ ] **Model combination:** Do we have enough time to test a justified hybrid/ensemble approach after the single-model tuning, or should it remain future work?
- [ ] **Prototype:** Do we agree to build a Streamlit results dashboard? Is live SUMO animation feasible, or should the first version focus on result visualization and model comparison?
- [ ] **Work allocation:** Who owns each remaining algorithm run, Part B tuning, scenario design, dashboard integration and report sections?

**Suggested agreement rule:** First agree on the scope, Part A comparison and Part B evaluation method. Then assign owners and deadlines. Avoid changing the shared environment, reward, seeds or metric definitions halfway through the comparison unless the whole team agrees and the affected experiments are rerun.

---

*This overview is a planning and coordination document. It does not replace the official assignment specification, the report template, the marking rubric or the tutor's latest instructions.*
