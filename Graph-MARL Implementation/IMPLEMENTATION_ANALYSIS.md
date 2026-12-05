# Source mapping and implementation plan

## Inputs inspected

- `OG Paper by sir.pdf` (32 pages, attached to the referenced chat)
- `rl_snapshot_results(1).zip` (the attached code and regenerated-results package)

The ZIP is a source package rather than a separate checked-out application repository. Its original files are kept intact under `work/rl_snapshot_results/`.

## Paper-to-code mapping

| Topic | Paper | Existing implementation | Extension decision |
|---|---|---|---|
| Environment | Discrete-time MDP; serverless demand, active containers, queue | `simulator.py`: `step_metrics`, causal rollout, one aggregate stream | Reuse its transition and metrics per service; sum service demand and scores |
| State | Eq. (10): demand, queue, capacity, utilization, gap, queue pressure, spike; derived features in Eqs. (4)-(8) | Tabular Q state is the 120 combinations of gap, queue pressure, spike, utilization; CAR/raw values are not used by that policy. DQN separately uses five continuous features including headroom | Graph node features are normalized per-service gap, queue pressure, spike, utilization, headroom. This is an explicit MARL adaptation; demand/queue/capacity remain represented in gap and queue pressure |
| Actions | Eq. (11): `{-1,0,+1}` scale down / hold / scale up | Adjust headroom by `0.06`, bounded `[0.92,1.70]`, then provision rounded trend estimate times headroom | Same action meanings and headroom limits, per service |
| Reward | Eq. (12): `-(αL + βCS + γO + δQ) + ρTP + κRU` | `rollout`: excess latency over base floor; unmet demand as dense cold-start penalty; `Q_now + dropped`; served throughput; instantaneous utilization scaled by 10 | Same implementation equation and Config coefficients per node; sum reward across nodes as one cooperative team reward |
| Workloads | Bursty, periodic, mixed; paper also describes Azure Functions data | `generate_workload` supplies synthetic bursty, periodic, mixed traces. No Azure trace is present in the ZIP | Reuse generated aggregate trace. Split it across nodes using documented weights for a clearly labeled synthetic multi-service illustration |
| Snapshot/fusion | EWMA + queue adjustment (Eqs. 17-21), weights `w1=min(0.9,e/E)` | `SnapshotProvisioner` and `Hybrid` branch implement it | Keep intact as the named RL-Snapshot baseline; MARL controls capacity directly and does not claim snapshot fusion |
| Capacity / queue | Bounds Eq. (19); queue-aware provisioning; paper does not specify detailed simulator dynamics | Config bounds; `step_metrics` has service rate 1, finite patience 1.4 and drops; queue penalty includes drops | Reuse same dynamics. MARL enforces the same aggregate `[C_min,C_max]` capacity budget across agents, with zero-capacity individual nodes allowed as a simulator adaptation |
| Evaluation | latency, cold-start rate, throughput, utilization, F1, queue; repeated trials on common workloads | `run_experiments.py`: Snapshot, PID, RNN, RL, Hybrid; bursty/periodic/mixed; seeded runs; metrics include latency percentiles and queue | Compare all five supplied methods plus Graph-MARL on identical traces/seeds; add no-edge ablation and per-seed CSV/plots |

## Missing source details (not inferred as facts)

Neither source defines a function dependency graph, per-function request traces, cross-service call routing, service-specific service rates/costs, or an Azure trace file. The paper's core simulator is a single aggregate stream. The illustrative multi-service run therefore uses an explicit synthetic partition and graph, and is not evidence about a real dependency topology. Graph edges provide neighbor context only; they do not invent inter-service call arrivals.

The paper's text says a moving average is used but does not give a window size; it describes utilization recursively without fully specifying that mapping; and its evaluation section reports throughput per unit time while the ZIP reports successful demand percentage. For parity, the extension follows the ZIP's executable definitions.

## Implementation plan

1. Add separate MARL and experiment files; do not edit the simulator or baseline files.
2. Use shared GAT parameters across service agents, decentralized per-node Q outputs, independent per-agent epsilon-greedy actions, and a single summed cooperative reward.
3. Reuse simulator demand generation, `step_metrics`, Config, and paper-aligned metric definitions.
4. Use common seeded traces for Hybrid and MARL; write raw per-seed results and plots.
5. Run a small smoke comparison, then scale up only if dependencies and runtime permit. Label all synthetic topology and partition assumptions.
