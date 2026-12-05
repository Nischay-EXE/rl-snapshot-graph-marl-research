"""Compare Graph-MARL with the unchanged Hybrid RL-Snapshot baseline.

Example (after installing requirements):
  python run_marl_comparison.py --episodes 2500 --seeds 5 --n-eval 10
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np
from simulator import (Config, WORKLOADS, generate_workload, rollout, QAgent,
                       SnapshotProvisioner, PIDProvisioner, RNNProvisioner)
from marl_graph import GraphMARL

METRICS = ["latency", "latency_p50", "latency_p90", "latency_p99",
           "cold_rate", "throughput", "utilization", "f1", "queue"]


def run(args):
    os.makedirs(args.outdir, exist_ok=True)
    weights = np.asarray(args.weights, dtype=float)
    weights /= weights.sum()
    edges = [] if args.no_graph_edges else [tuple(pair) for pair in args.edges]
    records = []
    started = time.time()
    for seed in range(args.seeds):
        cfg = Config(total_episodes=args.episodes, seed=seed)
        trace_rng = np.random.default_rng(1000 + seed)
        training_traces = [generate_workload("mixed", cfg.T, trace_rng)
                           for _ in range(args.episodes)]
        q_rng = np.random.default_rng(2000 + seed)
        graph_rng = np.random.default_rng(3000 + seed)
        q_agent = QAgent(cfg, q_rng)
        snap = SnapshotProvisioner(cfg)
        graph = GraphMARL(len(weights), edges, seed=seed, lr=args.lr, device=args.device)
        for ep, trace in enumerate(training_traces):
            rollout("RL", cfg, q_rng, trace, agent=q_agent, ep=ep,
                    snap=snap, train=True)
            eps = max(args.eps_end, args.eps_start * (1 - ep / max(1, args.episodes)))
            graph.train_episode(cfg, trace, weights, eps, graph_rng)
            if (ep + 1) % args.target_sync == 0:
                graph.sync_target()
        eval_trace_rng = np.random.default_rng(5000 + seed)
        for workload_index, workload in enumerate(WORKLOADS):
            for trial in range(args.n_eval):
                trace = generate_workload(workload, cfg.T, eval_trace_rng)
                paired_eval_seed = 6000 + seed * 1000 + workload_index * 100 + trial
                eval_methods = [
                    ("Snapshot", rollout("Snapshot", cfg, np.random.default_rng(paired_eval_seed),
                                         trace, snap=SnapshotProvisioner(cfg))),
                    ("PID", rollout("PID", cfg, np.random.default_rng(paired_eval_seed),
                                     trace, provisioner=PIDProvisioner(cfg))),
                    ("RNN", rollout("RNN", cfg, np.random.default_rng(paired_eval_seed), trace,
                                    provisioner=RNNProvisioner(cfg, np.random.default_rng(paired_eval_seed)))),
                    ("RL-only", rollout("RL", cfg, np.random.default_rng(paired_eval_seed), trace,
                                        agent=q_agent, ep=args.episodes, train=False)),
                    ("RL-Snapshot", rollout("Hybrid", cfg, np.random.default_rng(paired_eval_seed), trace,
                                            agent=q_agent, ep=args.episodes,
                                            snap=SnapshotProvisioner(cfg), train=False)),
                    ("Graph-MARL", graph.evaluate(cfg, trace, weights,
                                                  np.random.default_rng(paired_eval_seed))),
                ]
                for method, result in eval_methods:
                    records.append({"seed": seed, "workload": workload,
                                    "trial": trial, "method": method,
                                    **{k: float(result[k]) for k in METRICS}})
        print(f"seed {seed + 1}/{args.seeds} complete ({time.time()-started:.1f}s)", flush=True)

    csv_path = os.path.join(args.outdir, "marl_comparison.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    summary = {}
    method_names = ("Snapshot", "PID", "RNN", "RL-only", "RL-Snapshot", "Graph-MARL")
    for method in method_names:
        summary[method] = {metric: float(np.mean([r[metric] for r in records if r["method"] == method]))
                           for metric in METRICS}
    meta = {"episodes": args.episodes, "seeds": args.seeds, "n_eval": args.n_eval,
            "workloads": list(WORKLOADS), "weights": weights.tolist(), "edges": edges,
            "metrics": METRICS, "summary": summary, "device": str(graph.device),
            "note": "Illustrative synthetic service partition and graph; source paper/repository provide no dependency graph or per-service traces."}
    json_path = os.path.join(args.outdir, "marl_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    plot_path = os.path.join(args.outdir, "marl_comparison.png")
    plot_script = os.path.join(os.path.dirname(__file__), "plot_comparison.py")
    try:
        subprocess.run([sys.executable, plot_script, csv_path, plot_path], check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"CSV and JSON were saved; separate plot generation failed: {exc}",
              flush=True)
    print(json.dumps(summary, indent=2))
    print(f"Wrote {csv_path} and {json_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=2500)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--n-eval", type=int, default=10)
    p.add_argument("--outdir", default="data/marl")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                   help="device for the Graph-MARL neural network (auto uses CUDA when available)")
    p.add_argument("--eps-start", type=float, default=0.9)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--target-sync", type=int, default=20)
    p.add_argument("--weights", type=float, nargs="+", default=[0.5, 0.3, 0.2])
    p.add_argument("--edges", type=int, nargs=2, action="append", default=None,
                   metavar=("SOURCE", "TARGET"))
    p.add_argument("--no-graph-edges", action="store_true",
                   help="ablation: train/evaluate the same MARL policy without neighbor links")
    args = p.parse_args()
    if args.edges is None and not args.no_graph_edges:
        args.edges = [[0, 1], [1, 2]]
    elif args.edges is None:
        args.edges = []
    if len(args.weights) < 2 or any(w < 0 for w in args.weights) or sum(args.weights) <= 0:
        p.error("weights must contain at least two nonnegative values with positive sum")
    if any(max(e) >= len(args.weights) for e in args.edges):
        p.error("edge endpoint exceeds number of service weights")
    run(args)


if __name__ == "__main__":
    main()
