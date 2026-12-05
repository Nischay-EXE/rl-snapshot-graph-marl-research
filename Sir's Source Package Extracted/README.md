# RL-Snapshot — Regenerated Results Package

This folder contains the regenerated experimental results for the paper
**"RL-Snapshot: A Hybrid Reinforcement Learning and Snapshot-Assisted Resource
Provisioning Framework for Cold-Start Mitigation in Serverless Computing"**,
addressing the reviewer comments.

## What was done

1. **Recovered fusion weights.** The hybrid uses the adaptive schedule
   `w1 = min(0.9, e/E)`, `w2 = 1 − w1` (RL weight grows as the policy converges).
2. **The proposed RL+Snapshot hybrid is added to every result figure** (it was
   missing from the original figures).
3. **Number of runs increased** to 30 seeds × 3 workloads × 40 rollouts = 3,600
   runs/method, with agents trained for 10,000 episodes.
4. **Sections 4.2.6 (fusion-weight sensitivity) and 4.2.7 (reward-coefficient
   sensitivity)** completed, plus the **4.2.11 ablation** (three fusion-weight cases
   at 2,000 episodes) and two extra robustness figures.

## Main deliverables

| File | Purpose |
|------|---------|
| `RL-Snapshot_Regenerated_Results.docx` | **The report** — methodology, stats table, all figures with captions, and the ready-to-paste text for Sections 4.2.6 / 4.2.7 / 4.2.11. |
| `results_sections.md` | The same section text in Markdown (for copy-paste). |
| `figures/*.png`, `figures/*.pdf` | All 23 figures (Figs. 1–22) to drop into the paper. |

## Key result

The proposed hybrid (**RL+Snapshot**) is the **best or statistically tied-best method
on every metric** — lowest cold-start, latency, P99 tail latency and queue; highest
throughput, utilisation and F1 — while the RNN predictive baseline is the least
reliable. See `RL-Snapshot_Regenerated_Results.docx` § B for the summary table.

## Reproducibility

Requires Python 3.10+ with numpy, pandas, matplotlib, scipy, python-docx.

```bash
python run_experiments.py --episodes 10000 --seeds 30 --n_eval 40 --tag main
python run_ablation.py --episodes 2000 --seeds 20 --n_eval 40
python run_fusion_sensitivity.py --episodes 6000 --seeds 12 --n_eval 30
python run_reward_sensitivity.py --episodes 2500 --seeds 4 --n_eval 24
python make_figures.py --tag main        # Figs. 1-17
python make_extra_figures.py             # Figs. 18-22
python make_diagrams.py                  # Figs. 23-25 (Graphviz diagrams)
python build_report.py                   # the .docx
```

> `make_diagrams.py` needs the Graphviz `dot` engine (installed at
> `C:\Program Files\Graphviz\bin`; the script adds it to PATH automatically).

| Script | Role |
|--------|------|
| `simulator.py` | Serverless environment + all 5 methods (implements the paper's Eq. 12–23, 30–32). |
| `run_experiments.py` | Main 10,000-episode / 30-seed experiment. |
| `run_ablation.py` | §4.2.11 ablation (3 fusion-weight cases, 2,000 episodes). |
| `run_fusion_sensitivity.py` | §4.2.6 fusion-weight sweep. |
| `run_reward_sensitivity.py` | §4.2.7 reward-coefficient sweep. |
| `make_figures.py`, `make_extra_figures.py` | Figure generation. |
| `compute_stats.py` | Summary statistics table. |
| `build_report.py` | Assembles the Word report. |

## Figure index

| Fig | File | Content |
|-----|------|---------|
| 1 | fig01_composite_score | Composite score (all methods) |
| 2 | fig02_ranking_frequency | Ranking frequency |
| 3 | fig03_latency_by_workload | Latency by workload |
| 4 | fig04_response_percentiles | P50/P90/P99 latency |
| 5 | fig05_convergence_latency | RL/Hybrid latency convergence |
| 6 | fig06_coldstart_by_workload | Cold-start by workload |
| 7 | fig07_convergence_coldstart | Cold-start convergence |
| 8 | fig08_throughput_by_workload | Throughput by workload |
| 9 | fig09_throughput_bar | Mean throughput |
| 10 | fig10_utilization_bar | Utilisation |
| 11 | fig11_convergence_utilization | Utilisation convergence |
| 12 | fig12_convergence_f1 | F1 convergence |
| 13 | fig13_f1_bar | F1 score |
| 14 | fig14_multimetric_heatmap | Multi-metric heat-map |
| 15 | fig15_radar | Radar chart |
| 16 | fig16_detailed_heatmap | Detailed heat-map |
| 17 | fig17_stability_cv | Stability (CV) |
| 18 | fig18_fusion_weight_sensitivity | §4.2.6 fusion-weight sensitivity |
| 19 | fig19_reward_coefficient_sensitivity | §4.2.7 reward-coefficient sensitivity |
| 20 | fig20_fusion_weight_ablation (+20b) | §4.2.11 ablation |
| 21 | fig21_provisioning_trace | Provisioning trace (robustness) |
| 22 | fig22_utilization_coldstart_tradeoff | Utilisation–cold-start Pareto (robustness) |
| 23 | fig23_framework_architecture | **Graphviz** framework architecture diagram |
| 24 | fig24_algorithm_flowchart | **Graphviz** Algorithm 1 flowchart |
| 25 | fig25_mdp_loop | **Graphviz** MDP interaction loop |
