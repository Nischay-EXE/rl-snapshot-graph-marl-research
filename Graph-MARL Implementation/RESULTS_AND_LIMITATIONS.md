# Graph-MARL comparison: results and interpretation

## Experimental design

The supplied simulator and all original methods were preserved. Graph-MARL was evaluated alongside the five methods provided in the source package: Snapshot, PID, RNN, RL-only, and Hybrid RL-Snapshot. Both trained learners received the same training traces within each seed. Every method evaluated on the same held-out trace, with evaluation randomness reset to the same seed for that trace.

Each run used 100 training episodes and 3 random seeds. On the paper-generated workloads, both learned policies trained on the same mixed traces, then were evaluated on 3 traces each for bursty, periodic, and mixed demand. The three synthetic agents split the aggregate demand using weights 0.5/0.3/0.2, and use an illustrative directed chain (0→1→2). The source paper and code do not provide per-service traces or a dependency graph.

For the Azure Functions 2019 trace, application/function selection used day 1; days 1–10 were used for training and days 11–14 were held out. Invocation counts were binned into 200 simulator epochs per day. The top 3 functions from the selected busy application became agents in a complete coordination graph. The trace has no function-call links, so those links remain assumed. The same experiments were run with graph links disabled as an ablation. These 2019 results are not results on the later 2021 trace.

Azure contributes invocation demand only. Queue, latency, cold starts, capacity, and other outcomes come from the original simulator. These are trace-driven simulator results, not observed cloud performance.

## Azure Functions 2021: results to date and next graph experiment

The official 2021 invocation archive is prepared into five-minute bins. Application and function selection use the first 10 days only; the final 4 days are held out. The selected application has 15 functions observed during training, 197,152 training invocations, and 102,663 held-out invocations for those known functions. Two held-out calls for one test-only function are excluded to avoid selecting agents with test-period information. Held-out day 14 contains no requests, so it is excluded from aggregate performance scores; the day-level CSV retains it. Three active held-out days remain.

The runner compares Snapshot, PID, RNN, RL-only, RL-Snapshot, and Graph-MARL on the same held-out traces and simulator capacity/reward/metrics. Graph-MARL receives per-function demand; the single-controller methods receive aggregate demand, so this observation difference must be stated. CUDA accelerates the Graph-MARL network only; simulator transitions remain on the CPU. These are trace-driven simulator results, not measured Azure outcomes.

The full-graph and no-edge experiments were matched at 1,000 and 5,000 episodes, each with 5 seeds. The tables below use equal means over seed/day rows for the three active held-out days. Throughput and cold-start rate are additionally reported weighted by trace invocation volume because their simple day mean can give a quiet day too much weight.

### Five thousand episodes: full graph, no graph, and RL-Snapshot

| Method | Latency ↓ | P99 ↓ | Throughput, volume-weighted ↑ | Cold-start rate, volume-weighted ↓ | Utilization | F1 ↑ | Queue ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| RL-Snapshot | 54.427 | 131.385 | 92.35% | 16.70% | 50.66% | 54.10 | 6.656 |
| Graph-MARL, complete assumed graph | 48.661 | 60.858 | 88.41% | 22.76% | 35.06% | 41.86 | 0.759 |
| Graph-MARL, no graph links | 48.517 | 60.291 | 90.96% | 17.84% | 29.53% | 38.37 | 0.596 |
| Graph-MARL, demand-similarity graph | 48.612 | 60.261 | 89.12% | 20.44% | 31.18% | 39.20 | 0.698 |

At 5,000 episodes, the no-edge version did better than the complete-graph version on latency, P99, throughput, cold starts, and queue length. The complete graph had higher utilization and F1. Compared with RL-Snapshot, both MARL variants had lower latency and queue, but worse volume-weighted throughput and cold-start rate, as well as lower utilization and F1. Results are mixed; neither MARL variant is an overall winner.

Across the five seeds, no graph had lower cold-start rate and queue in all five, and higher throughput in four of five. This suggests the complete graph did not help the main service outcomes in this run. The 5-seed sample is still small and the graph is an assumption, so this is preliminary evidence rather than a general conclusion.

At 1,000 episodes, the complete graph had slightly better active-day averages than no graph on most reported metrics; by 5,000 episodes that pattern reversed for service outcomes. More training did not reliably improve the complete-graph version. The paired 5,000-episode runs took about 10 hours 9 minutes with graph links and 9 hours 1 minute without them on the user's GPU.

### Demand-similarity graph: 5,000-episode results

Because the trace has no function-call links, a third topology was constructed as an explicit proxy. `build_azure2021_demand_graph.py` reads only the first 10 training days, applies `log1p` to each function's five-minute invocation counts, and uses positive Pearson correlation to select up to two qualifying neighbors per function (minimum correlation 0.25; at least 10 jointly active bins). The selected pairs are symmetrized. The resulting graph has 20 undirected pairs (40 directed edges) among 15 functions; two functions are isolated. These are demand-similarity links, not actual dependencies. No held-out data is used to create them.

A one-episode smoke comparison completed successfully, confirming that the generated metadata loads and the pipeline writes CSV, JSON, and plot outputs. The full 5,000-episode, 5-seed run then completed in about 10 hours 13 minutes. The demand-similarity graph is generally between the complete graph and no graph: it improves volume-weighted throughput and cold starts versus the complete graph, but does not match no graph on those measures. Its P99 latency is nearly tied with no graph and better than the complete graph; its queue is also between those variants. This is evidence that graph construction matters, but does not show that this proxy graph improves overall outcomes over independent agents.

The 5,000-episode demand-similarity outputs are in `data/azure2021-5000ep-5seed-demand-graph/`. The builder used fixed, transparent training-only defaults (top two correlated neighbors, correlation at least 0.25, at least 10 jointly active bins); these settings were not optimized on the held-out data. Treat all three topology results as preliminary five-seed simulator evidence, not a claim about observed Azure performance.

## Reward-tuning validation setup and results

An initial calendar-day split of days 1–7 for training and days 8–10 for validation was rejected because the selected application has zero invocations on days 8–10. The active inner split used days 2–3 for training and active day 4 for validation. The demand-similarity graph was rebuilt from days 2–3 only. Final test days 11–14 were not used in reward selection. The service roster had been fixed by the earlier preparation using days 1–10, so day 4 contributed to roster selection; this is a limitation of this inner validation split. It does not expose the final held-out days.

The Azure 2021 runner accepts Graph-MARL-only overrides for the paper reward coefficients `beta_r` (cold-start penalty), `rho` (throughput reward), `gamma` (over-provision penalty), and `kappa` (utilization reward). Baseline methods and the source simulator remain unchanged. Three configurations were trained for 500 episodes across five seeds and evaluated on the same day-4 validation trace. The paper-aligned values are `beta_r=4.2`, `rho=1.0`, `gamma=1.2`, `kappa=0.8`; the exploratory variants doubled `beta_r`, then doubled both `beta_r` and `rho`.

| Method/configuration | Latency ↓ | P99 ↓ | Cold-start rate ↓ | Throughput ↑ | Utilization | F1 ↑ | Queue ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| RL-Snapshot baseline | 53.997 | 136.227 | 11.368% | 96.279% | 70.334% | 78.380 | 4.391 |
| Graph-MARL, paper-aligned reward | 48.388 ± 0.022 | 55.176 ± 0.367 | 10.142 ± 0.389% | 97.741 ± 0.242% | 49.777 ± 1.159% | 64.061 ± 1.048 | 0.587 ± 0.017 |
| Graph-MARL, doubled `beta_r` | 48.421 ± 0.060 | 56.000 ± 1.655 | 10.975 ± 1.377% | 97.390 ± 0.632% | 52.241 ± 4.086% | 65.744 ± 2.918 | 0.608 ± 0.043 |
| Graph-MARL, doubled `beta_r` and `rho` | 48.401 ± 0.020 | 55.195 ± 0.267 | 10.656 ± 0.837% | 97.595 ± 0.150% | 51.102 ± 4.081% | 64.924 ± 2.928 | 0.587 ± 0.020 |

Graph-MARL values are mean ± sample standard deviation across five seeds on one active validation day; RL-Snapshot values are means. Latency and queue use simulator units; rates are percentages. These are trace-driven simulator results, not measurements from Azure. With only five seeds and one validation day, differences are descriptive and are not a statistical significance claim.

On this validation trace, paper-aligned Graph-MARL beat RL-Snapshot on mean latency, P99 latency, cold-start rate, throughput, and queue length. It did not beat PID or Snapshot on cold-start rate (8.449% and 9.910%) or throughput (99.107% and 99.038%). All three MARL reward settings had substantially lower utilization and F1 than RL-Snapshot. The MARL variants that increased reward weights raised utilization and F1 a little, but worsened the main service measures slightly relative to the paper-aligned MARL control. In particular, doubling the cold-start penalty did not lower the measured cold-start rate, and doubling the throughput reward did not raise throughput.

Therefore, these trials do not show that reward reweighting improved Graph-MARL overall. Keep the paper-aligned coefficients: they were strongest among the tested MARL reward settings on most service measures, without changing the original baseline. This is not evidence that Graph-MARL is the overall best method. Validation covers only one active day and five seeds, and the fixed service roster was selected using the wider original training window. A matching 5,000-episode, 5-seed run using the full training window, a training-only demand-similarity graph, the default paper-aligned reward, and held-out days 11–14 is already saved in `data/azure2021-5000ep-5seed-demand-graph/`. Its final held-out comparison is reported earlier in this document, so the same long run does not need to be repeated.

A one-episode CUDA smoke run on the active day-4 split was only a pipeline check and was not used as performance evidence. Outputs from the three 500-episode validation runs are under `data/azure2021-reward-validation/reward-paper-control/`, `reward-cold-emphasis/`, and `reward-balanced/`.
## Paper-generated workloads: mean across the three profiles

Values are means over the 3 workload types, 3 seeds, and 3 test traces per workload. Latency and queue are simulator units; rates are percentages.

| Method | Latency ↓ | P99 ↓ | Cold starts ↓ | Throughput ↑ | Utilization | F1 ↑ | Queue ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Snapshot | 48.674 | 54.276 | 3.797% | 99.979% | 81.606% | 88.082% | 1.547 |
| PID | 48.489 | 53.001 | 3.277% | 99.986% | 81.601% | 88.249% | 1.005 |
| RNN | 54.163 | 116.199 | 15.126% | 91.029% | 76.721% | 80.526% | 6.761 |
| RL-only | 48.247 | 51.496 | 1.890% | 99.943% | 80.799% | 88.533% | 0.396 |
| RL-Snapshot | 48.222 | 51.363 | 1.770% | 99.997% | 81.108% | 88.769% | 0.398 |
| Graph-MARL | 48.509 | 52.651 | 5.165% | 99.294% | 80.058% | 86.167% | 1.160 |

RL-Snapshot is strongest overall in this pilot. Graph-MARL does not beat the existing methods on the combined service outcomes. Its higher utilization than some methods is not enough to offset higher cold-start rate, latency, and queue.

The per-profile CSVs show that this pattern varies by workload. Graph-MARL with the assumed chain has average cold-start rates of 9.32% (bursty), 2.16% (periodic), and 4.01% (mixed); RL-Snapshot records 2.92%, 0.83%, and 1.56%, respectively.

## Azure Functions trace: held-out days 11–14

Values are means over 4 held-out days and 3 seeds.

| Method | Latency ↓ | P99 ↓ | Cold starts ↓ | Throughput ↑ | Utilization | F1 ↑ | Queue ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Snapshot | 50.655 | 62.416 | 0.921% | 100.000% | 98.667% | 98.873% | 8.586 |
| PID | 49.562 | 56.996 | 0.868% | 100.000% | 98.615% | 98.873% | 4.734 |
| RNN | 54.703 | 93.257 | 2.218% | 99.130% | 96.693% | 97.234% | 16.708 |
| RL-only | 48.944 | 54.869 | 0.449% | 100.000% | 96.386% | 97.943% | 2.935 |
| RL-Snapshot | 49.140 | 55.832 | 0.462% | 100.000% | 96.469% | 97.980% | 3.624 |
| Graph-MARL | 49.147 | 66.211 | 1.084% | 99.934% | 92.223% | 95.418% | 3.617 |

RL-only has the strongest Azure-trace latency, P99, cold-start, and queue values in this run. Graph-MARL's average latency is close to RL-Snapshot, but its P99 latency and cold-start rate are worse.

## Does the graph help?

| Workload | Graph-MARL with edges: latency / cold starts | Same learner with no edges: latency / cold starts |
|---|---:|---:|
| Synthetic, bursty | 48.643 / 9.319% | 48.323 / 6.923% |
| Synthetic, periodic | 48.407 / 2.162% | 48.050 / 0.656% |
| Synthetic, mixed | 48.476 / 4.013% | 48.112 / 1.979% |
| Azure held-out days | 49.147 / 1.084% | 49.458 / 1.146% |

The assumed chain does not help on the synthetic partition in this pilot, while the complete assumed graph gives a small improvement over no links on Azure latency and cold starts. The effect is not consistent across workload types. This cannot establish that a real dependency graph would help; it shows that topology is an experimental variable worth testing.

## What the evidence supports

- The Graph-MARL implementation trains and runs in the supplied simulator, and its actions and outcomes can be compared under shared test conditions.
- On these pilot settings, Graph-MARL has **not** outperformed the paper's methods overall.
- The Azure invocation data and paper-generated workloads enable evaluation without an additional dataset from the instructor.
- The dependency graph is still an explicit assumption. The paper and Azure trace do not provide measured function dependencies.
- The source package's main baseline experiment is configured for 10,000 episodes, 30 seeds, and 40 evaluation traces per workload. This extension pilot uses 100 episodes and 3 seeds, so it is preliminary and should not be presented as a final statistical result.
- The paper mentions future directions such as DQN/PPO and other extensions; it does not itself prescribe Graph-MARL or a service graph. Graph-MARL is the requested extension, reusing the paper's executable environment, action set, and reward terms where possible.

## Reproducible outputs

- Paper-to-code mapping and assumptions: `IMPLEMENTATION_ANALYSIS.md`
- All-method synthetic results: `data/synthetic-all-methods-results/`
- Synthetic no-edge ablation: `data/synthetic-no-graph-results/`
- All-method Azure results: `data/azure-all-methods-results/`
- Azure no-edge ablation: `data/azure-no-graph-results/`
- Training-only demand-similarity graph metadata: `data/azure2021/azure2021_trace_metadata_demand_graph.json`
- Demand-graph smoke output (pipeline check only): `data/azure2021-demand-graph-smoke/`
- Demand-graph 5,000-episode outputs: `data/azure2021-5000ep-5seed-demand-graph/`
- Reward-validation split and graph metadata: `data/azure2021-reward-validation/`
- Reward-override smoke output (pipeline check only): `data/azure2021-reward-validation/reward-balanced-smoke/`
- Main instructions: `README.md`

The Azure source is documented at [Azure Functions Dataset 2019](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md).
