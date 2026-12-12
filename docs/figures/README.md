# Figures

Place reproducible plots generated from committed result CSVs here, for example:

- `training_curves.png`
- `waiting_time_comparison.png`
- `queue_length_comparison.png`
- `throughput_comparison.png`

Every figure used in the report should be reproducible from the CSV files in `results/`. Include axis labels, units, legends and a caption in the report. Do not upload screenshots of plots when a clean exported figure can be generated from the source data.

## Report figures in this folder

| File | Report figure | Made by |
|---|---|---|
| `fig1_sumo_eda.png` … `fig5_part_b_comparison.png` | Figures 1–4 and 6 (old Figure 5) | `python generate_report_figures.py` |
| `fig_phase_behaviour.png` | Figure 5 (Section 5.4) | `python generate_extra_report_figures.py` |
| `fig_scenario_waiting.png` | Figure 7 (Section 6.3) | `python generate_extra_report_figures.py` |
| `fig_scenario_adaptation.png` | Figure 8 (Section 6.3) | `python generate_extra_report_figures.py` |
| `fig_before_after_timeseries.png` | Figure 9 (Section 6.4) | `python generate_extra_report_figures.py` |
| `fig_dashboard_partb.png`, `fig_dashboard_replay.png` | Figures 10–11 (Section 7.5) | Screenshots of `streamlit run dashboard/Dashboard.py` |

The text that goes with these figures is in `docs/report/Report_update_pack.docx`.
