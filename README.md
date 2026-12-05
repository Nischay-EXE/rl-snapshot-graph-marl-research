# RL-Snapshot Research Project: Graph-MARL Extension

This private repository brings together the instructor-provided RL-Snapshot paper and source package, the Graph-MARL extension, experiment outputs, and the project findings.

## Start here

1. Read [Project Findings](Project%20Findings.md) for the concise project summary.
2. See [Graph-MARL Implementation](Graph-MARL%20Implementation/README.md) for setup, data preparation, and commands to reproduce experiments.
3. Read [Results and Limitations](Graph-MARL%20Implementation/RESULTS_AND_LIMITATIONS.md) for the detailed comparisons, validation results, and caveats.
4. The supplied PDF and ZIP are retained in `Sir's Original Files/`; the extracted source package is in `Sir's Source Package Extracted/`.
5. `Project Report.pdf` is an earlier project report. Use the Markdown results report above for the latest Azure 2021 reward-validation outcomes.

## Current findings

Graph-MARL has been implemented and compared with Snapshot, PID, RNN, RL-only, and RL-Snapshot using the supplied simulator. The 5,000-episode, five-seed Azure 2021 comparison shows a trade-off: Graph-MARL substantially reduces simulator latency and queue length, while its cold-start, throughput, utilization, and F1 results do not establish an overall win. The reward-weight experiments did not improve the main service measures over the paper-aligned reward.

The Azure invocation trace does not contain function-call dependency links. The sparse graph used in the extension is built from training-only demand similarity and is a coordination proxy, not an observed service-dependency graph. Azure provides invocation demand; latency, cold-start, and queue results are produced by the simulator, not measured from a live Azure deployment.

## Data and generated files

Prepared binned trace files and experiment CSV/JSON/plot outputs are included. The full raw Azure 2021 archive and extracted invocation log are excluded because they are large; follow the data instructions in the implementation README to obtain and prepare them. Local Conda environments and package caches are also excluded.