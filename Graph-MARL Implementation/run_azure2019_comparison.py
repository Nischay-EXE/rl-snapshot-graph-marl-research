"""Compare RL-Snapshot and Graph-MARL on the paper-cited Azure invocation trace."""
import argparse
import csv
import json
import os
import time

import numpy as np

from simulator import (Config, QAgent, SnapshotProvisioner, PIDProvisioner,
                       RNNProvisioner, rollout)
from marl_graph import GraphMARL

METRICS = ["latency", "latency_p50", "latency_p90", "latency_p99",
           "cold_rate", "throughput", "utilization", "f1", "queue"]


def read_split(path, functions):
    days = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            day = int(row["day"])
            values = np.asarray([float(row[name]) for name in functions], dtype=np.float32)
            days.setdefault(day, []).append(values)
    return {day: np.stack(rows) for day, rows in days.items()}


def run(args):
    with open(args.metadata, encoding="utf-8") as f:
        metadata = json.load(f)
    functions = metadata["functions"]
    edges = [] if args.no_graph_edges else [tuple(edge) for edge in metadata["graph_edges"]]
    train = read_split(args.train, functions)
    test = read_split(args.test, functions)
    if not train or not test:
        raise ValueError("training and held-out Azure day files must both contain selected functions")
    train_total = np.concatenate([day.sum(1) for day in train.values()])
    calibration = max(float(np.percentile(train_total, args.calibration_percentile)), 1e-9)
    scale = Config().C_max / calibration
    train = {d: x * scale for d, x in train.items()}
    test = {d: x * scale for d, x in test.items()}
    weights = np.maximum(np.concatenate(list(train.values())).mean(0), 1e-6)
    weights /= weights.sum()
    train_days = sorted(train)
    test_days = sorted(test)
    schedule = np.random.default_rng(771).choice(train_days, size=args.episodes)

    os.makedirs(args.outdir, exist_ok=True)
    records = []
    started = time.time()
    for seed in range(args.seeds):
        cfg = Config(total_episodes=args.episodes, T=args.epochs_per_day)
        q_rng = np.random.default_rng(2000 + seed)
        graph_rng = np.random.default_rng(3000 + seed)
        q_agent = QAgent(cfg, q_rng)
        snapshot = SnapshotProvisioner(cfg)
        graph_agent = GraphMARL(len(functions), edges, seed=seed, lr=args.lr, device=args.device)
        for ep, day in enumerate(schedule):
            service_trace = train[int(day)]
            rollout("RL", cfg, q_rng, service_trace.sum(1), agent=q_agent,
                    ep=ep, snap=snapshot, train=True)
            epsilon = max(args.eps_end, args.eps_start * (1 - ep / max(1, args.episodes)))
            graph_agent.train_episode(cfg, service_trace, weights, epsilon, graph_rng)
            if (ep + 1) % args.target_sync == 0:
                graph_agent.sync_target()
        for day in test_days:
            service_trace = test[day]
            eval_seed = 40000 + seed * 100 + int(day)
            aggregate = service_trace.sum(1)
            eval_methods = [
                ("Snapshot", rollout("Snapshot", cfg, np.random.default_rng(eval_seed),
                                     aggregate, snap=SnapshotProvisioner(cfg))),
                ("PID", rollout("PID", cfg, np.random.default_rng(eval_seed), aggregate,
                                 provisioner=PIDProvisioner(cfg))),
                ("RNN", rollout("RNN", cfg, np.random.default_rng(eval_seed), aggregate,
                                provisioner=RNNProvisioner(cfg, np.random.default_rng(eval_seed)))),
                ("RL-only", rollout("RL", cfg, np.random.default_rng(eval_seed), aggregate,
                                    agent=q_agent, ep=args.episodes, train=False)),
                ("RL-Snapshot", rollout("Hybrid", cfg, np.random.default_rng(eval_seed), aggregate,
                                        agent=q_agent, ep=args.episodes,
                                        snap=SnapshotProvisioner(cfg), train=False)),
                ("Graph-MARL", graph_agent.evaluate(cfg, service_trace, weights,
                                                    np.random.default_rng(eval_seed))),
            ]
            for method, result in eval_methods:
                records.append({"seed": seed, "test_day": int(day), "method": method,
                                **{metric: float(result[metric]) for metric in METRICS}})
        print(f"seed {seed + 1}/{args.seeds} complete ({time.time()-started:.1f}s)", flush=True)

    csv_path = os.path.join(args.outdir, "azure2019_comparison.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    methods = ("Snapshot", "PID", "RNN", "RL-only", "RL-Snapshot", "Graph-MARL")
    summary = {method: {metric: float(np.mean([r[metric] for r in records if r["method"] == method]))
                        for metric in METRICS} for method in methods}
    config = {"episodes": args.episodes, "seeds": args.seeds,
              "train_days": train_days, "test_days": test_days,
              "epochs_per_day": args.epochs_per_day,
              "load_scale": scale,
              "load_scale_method": f"C_max / training aggregate p{args.calibration_percentile}; no test-day data used",
              "functions": functions, "coordination_edges": edges,
              "device": str(graph_agent.device),
              "summary": summary,
              "limitations": metadata["limitations"] + [
                  "Training days are resampled by episode; held-out days remain separate.",
                  "The paper's simulator supplies outcome physics; only workload invocations come from Azure."]}
    json_path = os.path.join(args.outdir, "azure2019_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = ("latency", "latency_p99", "cold_rate", "throughput", "utilization", "f1", "queue")
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, metric in zip(axes.flat, metrics):
        values = [[r[metric] for r in records if r["method"] == method] for method in methods]
        ax.boxplot(values, tick_labels=methods, showfliers=False)
        ax.set_title(metric.replace("_", " ")); ax.tick_params(axis="x", rotation=15)
    for ax in axes.flat[len(metrics):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "azure2019_comparison.png"), dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))
    print(f"Wrote {csv_path} and {json_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metadata", default="data/azure2019/azure2019_trace_metadata.json")
    p.add_argument("--train", default="data/azure2019/azure2019_train.csv")
    p.add_argument("--test", default="data/azure2019/azure2019_test.csv")
    p.add_argument("--outdir", default="data/azure2019-results")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                   help="device for the Graph-MARL neural network (auto uses CUDA when available)")
    p.add_argument("--eps-start", type=float, default=0.9)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--target-sync", type=int, default=20)
    p.add_argument("--no-graph-edges", action="store_true",
                   help="ablation: train/evaluate the same MARL policy without neighbor links")
    p.add_argument("--epochs-per-day", type=int, default=200)
    p.add_argument("--calibration-percentile", type=int, default=95)
    a = p.parse_args()
    if not 50 <= a.calibration_percentile <= 100:
        p.error("calibration percentile must be between 50 and 100")
    run(a)


if __name__ == "__main__":
    main()
