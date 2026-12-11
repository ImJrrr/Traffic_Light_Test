# [Algorithm Name] — Implementation and Results

> Replace all bracketed prompts with facts from the actual code and committed experiment files. Do not invent missing training logs, parameters or results.

## 1. Algorithm overview

[Briefly explain the algorithm and why it is included in the traffic-signal experiment.]

## 2. Project implementation

- State/observation used: [describe from code]
- Action space: [describe from code]
- Reward: [describe from shared configuration]
- Policy/controller: [describe actual implementation]

## 3. Training configuration

- Training seed: [value; write N/A for Fixed-Time]
- Evaluation configuration seed: [value]
- Training budget: [actual environment steps; write N/A for Fixed-Time]
- Library and version: [actual]
- Important algorithm-specific parameters: [actual values/defaults]
- Source commit SHA: [commit used for this run]

## 4. Evaluation results

| Metric | Mean | Standard deviation | Unit / interpretation |
|---|---:|---:|---|
| Episode reward | [value] | [value if recorded] | reward |
| Waiting time | [value] | [value] | seconds |
| Queue length | [value] | [value] | halted vehicles per incoming lane |
| Throughput | [value] | [value if calculated] | arrived vehicles per episode |

State clearly whether each standard deviation is across evaluation episodes or independent training seeds.

## 5. Training behaviour

[Discuss the actual training log or curve. If no training log was generated, say so and do not claim convergence.]

## 6. Discussion

[Interpret the results, strengths, weaknesses and possible reasons for the observed behaviour. Support statements with the episode CSV and summary CSV.]

## 7. Limitations

[Discuss single-training-seed limitation, simulation scope and any deviations from the shared protocol.]

## 8. Evidence files

- Episode CSV: [path]
- Summary CSV: [path]
- Model/Q-table: [path]
- Training log: [path or N/A]
- Run configuration: [path]
