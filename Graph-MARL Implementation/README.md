# RL-Snapshot Graph-MARL Extension

This package adds one Graph-MARL comparison method alongside the supplied RL-Snapshot simulator. `simulator.py` is copied unchanged from the source ZIP. The extension files are `marl_graph.py` and `run_marl_comparison.py`.

## Method

- One node and policy output per service; all nodes share a two-layer graph-attention Q network.
- Each node selects scale down / hold / scale up using the paper's action set and the source simulator's headroom step and bounds.
- Agents receive the same cooperative reward: sum of service rewards using the existing simulator's implementation of the paper's latency, cold-start, over-provisioning, queue, throughput, and utilization terms.
- The action is selected per node from its graph embedding. Training uses the shared team return.
- Aggregate capacity is projected into the source simulator's `[C_min, C_max]` range.
- The comparison trains the original tabular learner and MARL on identical mixed training traces, then evaluates all five supplied methods (Snapshot, PID, RNN, RL-only, Hybrid RL-Snapshot) and Graph-MARL on identical traces for bursty, periodic, and mixed workloads.
- Output includes per-trial CSV, summary JSON, and (when Matplotlib is installed) metric comparison plots.

## Paper-aligned workloads

The original simulator's `generate_workload` creates the paper's bursty, periodic, and mixed synthetic workload profiles. `run_marl_comparison.py` trains the tabular learner and Graph-MARL on identical mixed traces, then evaluates the five supplied methods plus Graph-MARL on the same held-out traces. Evaluation randomness is reset to the same seed for each method on each trace. This preserves the original simulator, action/reward implementation, capacity bound, and metrics.

The original paper's public trace evaluation uses the Azure Functions 2019 dataset. This project also adds the user-selected Azure Functions Invocation Trace 2021 as a separate extension workload; it is not the original paper's trace. The paper does not specify Graph-MARL or a service graph.

## Azure Functions 2021 trace experiment

The official [Azure Functions Invocation Trace 2021](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md) contains per-invocation app/function IDs, end timestamps, and durations across two weeks. `prepare_azure2021_trace.py` infers invocation start as `end_timestamp - duration`, bins starts into five-minute intervals, and uses the first 10 days for training and the last 4 days for held-out evaluation. Application and function selection use training days only. This produces one application with 15 training-seen functions. Two held-out invocations for a previously unseen function are excluded.

The trace has no function-call dependency graph or provisioning outcomes. The default metadata uses a complete directed coordination graph among those 15 functions as an explicit assumption; `--no-graph-edges` provides the no-edge ablation. A second option builds a sparse demand-similarity graph from training days only. Its edges are correlated-demand links, not observed call dependencies. The unchanged paper simulator supplies capacity, queue, latency, cold-start, reward, and metric behavior. Duration is used only to infer invocation start; it does not replace the simulator's service-time model. Results are trace-driven simulator outcomes, not measurements from Azure. Invocation scaling is calculated from training data only. The trace is CC-BY; cite the accompanying SOSP 2021 paper as requested by the official release.

### Training-only demand-similarity graph

`build_azure2021_demand_graph.py` reads only `azure2021_train.csv` and creates a separate metadata file. It correlates each function's `log1p` five-minute demand series across training days, keeps up to two positive-correlation neighbors per function (correlation at least 0.25 and at least 10 jointly active bins), and symmetrizes the selected links. This produces a demand-similarity coordination graph; it must not be described as a real Azure dependency graph.

For the prepared data, the default settings produced 20 undirected similarity pairs (40 directed GAT edges) among 15 function agents; two agents have no qualifying links and use only their own state. This graph was derived from days 1–10, without reading the held-out days. Rebuild it with:

```powershell
& .\.conda-env\python.exe build_azure2021_demand_graph.py --metadata data/azure2021/azure2021_trace_metadata.json --train data/azure2021/azure2021_train.csv --output data/azure2021/azure2021_trace_metadata_demand_graph.json
```

Smoke-check the new metadata before a long run:

```powershell
& .\.conda-env\python.exe run_azure2021_comparison.py --metadata data/azure2021/azure2021_trace_metadata_demand_graph.json --episodes 1 --seeds 1 --device cuda --outdir data/azure2021-demand-graph-smoke
```

The matched long-run command uses the same workload, seeds, and baselines as the earlier 5,000-episode experiments:

```powershell
& .\.conda-env\python.exe run_azure2021_comparison.py --metadata data/azure2021/azure2021_trace_metadata_demand_graph.json --episodes 5000 --seeds 5 --device cuda --outdir data/azure2021-5000ep-5seed-demand-graph
```

### Step 2: Graph-MARL reward tuning on validation data

For this selected application, training days 8–10 have no invocations. The reward-tuning split therefore uses active days 2–3 for training and day 4 for validation. The final held-out days 11–14 remain untouched. The application/function roster was fixed by the original preparation step using the original training window; validation is an inner tuning split, not final evidence.

Create the split and a demand graph using only the training days:

```powershell
& .\.conda-env\python.exe prepare_azure2021_validation_split.py --source data/azure2021/azure2021_train.csv --outdir data/azure2021-reward-validation --train-days 2 3 --validation-days 4
& .\.conda-env\python.exe build_azure2021_demand_graph.py --metadata data/azure2021/azure2021_trace_metadata.json --train data/azure2021-reward-validation/azure2021_train_days_02_03.csv --output data/azure2021-reward-validation/azure2021_validation_demand_graph_metadata.json --training-days 2 3
```

Compare these Graph-MARL reward settings on the same validation split, episodes, and seeds. The original methods and paper coefficients remain the control; overrides apply only to Graph-MARL. `beta_r` is the cold-start penalty and `rho` is the served-throughput reward. The doubled values are exploratory variants, not paper-prescribed settings.

```powershell
# Paper-aligned reward control
& .\.conda-env\python.exe run_azure2021_comparison.py --metadata data/azure2021-reward-validation/azure2021_validation_demand_graph_metadata.json --train data/azure2021-reward-validation/azure2021_train_days_02_03.csv --test data/azure2021-reward-validation/azure2021_validation_day_04.csv --episodes 500 --seeds 5 --device cuda --evaluation-split validation --outdir data/azure2021-reward-validation/reward-paper-control

# Cold-start emphasis
& .\.conda-env\python.exe run_azure2021_comparison.py --metadata data/azure2021-reward-validation/azure2021_validation_demand_graph_metadata.json --train data/azure2021-reward-validation/azure2021_train_days_02_03.csv --test data/azure2021-reward-validation/azure2021_validation_day_04.csv --episodes 500 --seeds 5 --device cuda --graph-beta-r 8.4 --evaluation-split validation --outdir data/azure2021-reward-validation/reward-cold-emphasis

# Cold-start and throughput emphasis
& .\.conda-env\python.exe run_azure2021_comparison.py --metadata data/azure2021-reward-validation/azure2021_validation_demand_graph_metadata.json --train data/azure2021-reward-validation/azure2021_train_days_02_03.csv --test data/azure2021-reward-validation/azure2021_validation_day_04.csv --episodes 500 --seeds 5 --device cuda --graph-beta-r 8.4 --graph-rho 2.0 --evaluation-split validation --outdir data/azure2021-reward-validation/reward-balanced
```

The three validation runs are complete. On day 4, the paper-aligned reward was strongest among the tested Graph-MARL settings on latency, tail latency, cold starts, throughput, and queue; the increased weights did not improve cold starts or throughput. The variants slightly raised utilization/F1 but remained below RL-Snapshot on both. Keep the paper-aligned reward. These five-seed results cover one active day, and the roster was selected earlier using days 1–10, so day 4 contributed to roster selection; days 11–14 remain held out. The matching 5,000-episode, 5-seed full-window held-out comparison with the paper-aligned reward is already available in `data/azure2021-5000ep-5seed-demand-graph/`; see `RESULTS_AND_LIMITATIONS.md`. Do not repeat that long run unless the model or configuration changes. The original RL-Snapshot implementation remains unchanged.

The trace is already prepared in `data/azure2021`. Run a small smoke comparison first:

```powershell
& .\.conda-env\python.exe run_azure2021_comparison.py --episodes 1 --seeds 1 --device cuda --outdir data/azure2021-smoke
```

For a matched Graph and no-graph comparison, use the same episode and seed counts and separate output folders:

```powershell
& .\.conda-env\python.exe run_azure2021_comparison.py --episodes 100 --seeds 3 --device cuda --outdir data/azure2021-graph
& .\.conda-env\python.exe run_azure2021_comparison.py --episodes 100 --seeds 3 --device cuda --no-graph-edges --outdir data/azure2021-no-graph
```

Each run evaluates Snapshot, PID, RNN, RL-only, RL-Snapshot, and Graph-MARL on the same held-out application days. The smoke run checks that the pipeline executes; it is not enough to support a performance claim. Select and report a larger training budget for final results. The older 2019 adapter remains available as `prepare_azure2019_trace.py` and `run_azure2019_comparison.py`; its results are separate from this 2021 experiment.

For long runs, the Azure 2021 runner writes `azure2021_seed_NN.csv` after each completed seed and updates `azure2021_checkpoint.json`. If interrupted, rerun the exact same command with `--resume` and the same output folder. Completed seeds are skipped; an interrupted seed starts again from its beginning. The saved run configuration is checked to prevent resuming with different experiment settings.

```powershell
& .\.conda-env\python.exe run_azure2021_comparison.py --episodes 1000 --seeds 5 --device cuda --outdir data/azure2021-graph --resume
```
For the paper-generated workload experiment, run a matched graph ablation with `--no-graph-edges --outdir data/synthetic-no-graph-results`. The original method comparison and ablation results are described in `RESULTS_AND_LIMITATIONS.md`.

The baseline simulator itself uses synthetic traces and its own explicit choices for queue patience, reward scaling, and metric calculation. The MARL extension reuses those executable definitions for parity. See `IMPLEMENTATION_ANALYSIS.md` for the paper-to-code mapping and additional unspecified paper details.

The latest recorded paper-aligned experiment tables and caveats are in `RESULTS_AND_LIMITATIONS.md`.

## Requirements and run

For the VS Code Conda and CUDA setup, see [ENVIRONMENT_SETUP.md](ENVIRONMENT_SETUP.md). The project has `environment.yml` for Conda packages, `requirements-gpu.txt` for the official CUDA PyTorch wheel, and `.vscode/settings.json` to select the project environment.

The Graph-MARL network uses CUDA automatically when available. Add `--device cpu` to force CPU or `--device cuda` to require a CUDA GPU. Workload generation, simulator transitions, and metric calculations still run on the CPU.

The Azure 2021 adapter and the training-only demand-similarity graph have passed a one-episode CUDA smoke run. The smoke output is a pipeline check only; use the 5,000-episode command above for the next full demand-similarity experiment.

```powershell
& .\.conda-env\python.exe run_azure2021_comparison.py --episodes 1 --seeds 1 --device cuda --outdir data/azure2021-smoke
```

The default graph is the directed chain `0 → 1 → 2`; the GAT uses separate incoming and outgoing neighbor messages. These edges are illustrative because the sources provide no dependency graph. For another topology, repeat `--edges SOURCE TARGET`; provide one nonnegative `--weights` value per service. The weights are normalized to sum to one.

Example:

```powershell
python run_marl_comparison.py --weights 0.5 0.3 0.2 --edges 0 1 --edges 1 2
```

Results are written to `data/marl/`. Recreate the key-metric plots from a comparison CSV with `plot_comparison.py`. A short smoke run can use `--episodes 30 --seeds 1 --n-eval 1` after installing requirements.
