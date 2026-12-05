# Graph-MARL comparison: results and interpretation

## Experimental design

The supplied simulator and all original methods were preserved. Graph-MARL was evaluated alongside the five methods provided in the source package: Snapshot, PID, RNN, RL-only, and Hybrid RL-Snapshot. Both trained learners received the same training traces within each seed. Every method evaluated on the same held-out trace, with evaluation randomness reset to the same seed for that trace.

Each run used 100 training episodes and 3 random seeds. On the paper-generated workloads, both learned policies trained on the same mixed traces, then were evaluated on 3 traces each for bursty, periodic, and mixed demand. The three synthetic agents split the aggregate demand using weights 0.5/0.3/0.2, and use an illustrative directed chain (0→1→2). The source paper and code do not provide per-service traces or a dependency graph.

For the Azure Functions 2019 trace, application/function selection used day 1; days 1–10 were used for training and days 11–14 were held out. Invocation counts were binned into 200 simulator epochs per day. The top 3 functions from the selected busy application became agents in a complete coordination graph. The trace has no function-call links, so those links remain assumed. The same experiments were run with graph links disabled as an ablation.

Azure contributes invocation demand only. Queue, latency, cold starts, capacity, and other outcomes come from the original simulator. These are trace-driven simulator results, not observed cloud performance.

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

The four result folders under `Graph-MARL Implementation/data` contain the raw CSVs, summaries, and plots for the all-method comparisons and no-edge ablations. `IMPLEMENTATION_ANALYSIS.md` maps the paper to the code, and the implementation `README.md` gives run instructions. The Azure source is documented at [Azure Functions Dataset 2019](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md).

## Updated status: Azure 2021 and reward validation

The project now includes matched Azure Functions Invocation Trace 2021 comparisons at 1,000 and 5,000 training episodes across five seeds. The final held-out window is days 11–14; day 14 has no requests for the selected application and is excluded from aggregate performance. The 5,000-episode demand-similarity graph run is the main held-out result. It is fully documented with the complete/no-graph ablations in `Graph-MARL Implementation/RESULTS_AND_LIMITATIONS.md`.

A separate reward-validation study trained on active days 2–3 and validated on active day 4, with five seeds and 500 episodes per seed. Doubling the cold-start penalty, with or without a doubled throughput reward, did not improve those measured outcomes. The paper-aligned reward remains the selected setting. Validation covers one active day and the service roster had been selected using the wider original training window, so this is preliminary tuning evidence, not a generalization claim.

Across the full held-out Azure comparison, Graph-MARL improves latency and queue length relative to RL-Snapshot, but does not win all service measures: the results show trade-offs in cold starts, throughput, utilization, and F1. The graph is based on correlated invocation demand because the trace contains no actual function dependency links. All Azure latency and queue outcomes are simulator-generated, not observed cloud measurements.

For the current full results, commands, and limitations, use [the implementation README](Graph-MARL%20Implementation/README.md) and [the detailed results report](Graph-MARL%20Implementation/RESULTS_AND_LIMITATIONS.md).