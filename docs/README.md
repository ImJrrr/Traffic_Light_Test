# Documentation and Report Guide

This folder contains project documentation templates and experiment-recording guidance.

## Suggested report flow

Use the assignment brief and marking rubric as the authority for official Part names and numbering. The outline below is a content guide; it does not replace the lecturer's required structure.

1. **Introduction** — traffic-signal problem, motivation, project objectives and scope.
2. **Environment and problem formulation** — SUMO network, traffic demand, observation/state, action space and reward.
3. **Methodology and experimental setup** — common simulation settings, seeds, training budget, evaluation protocol and metrics.
4. **Algorithm implementation** — Fixed-Time, Tabular Q-Learning, DQN, A2C and PPO. Explain the actual implementation and parameters used.
5. **Results and analysis** — episode-level and aggregate metrics, training behaviour, comparison plots and interpretation.
6. **Discussion** — why methods differ, limitations, reproducibility and threats to a fair comparison.
7. **Conclusion and future work** — findings supported by the results and realistic next steps.
8. **Appendix** — configuration tables, additional plots and supplementary outputs where permitted.

## Suggested team writing split

- Shared methodology/configuration and final cross-algorithm comparison: coordinated by the team lead.
- Each algorithm owner writes that algorithm's implementation and result subsection.
- One person checks that all values in the report match the committed CSV files.
- Do not write a performance conclusion before all algorithms have completed the same evaluation protocol.

## Templates

- [Algorithm result template](ALGORITHM_RESULT_TEMPLATE.md)
- [Results upload checklist](RESULTS_CHECKLIST.md)
- Shared numeric settings: [experiment_config.md](../configs/experiment_config.md)

## Reporting rules

- Cite the exact result CSV used for each reported number.
- State whether a standard deviation is across evaluation episodes or across independent training seeds.
- Do not describe Fixed-Time's evaluation configuration seed as a training seed.
- Do not claim convergence unless the training log/curve supports it.
- Do not call one algorithm "best" based on one metric alone; discuss waiting time, queue length, throughput and reward together.
