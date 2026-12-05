"""Compare the original provisioning methods and Graph-MARL on Azure 2021."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import replace

import numpy as np
import torch

from simulator import (Config, QAgent, SnapshotProvisioner, PIDProvisioner,
                       RNNProvisioner, rollout)
from marl_graph import GraphMARL

METRICS = ["latency", "latency_p50", "latency_p90", "latency_p99",
           "cold_rate", "throughput", "utilization", "f1", "queue"]
METHODS = ("Snapshot", "PID", "RNN", "RL-only", "RL-Snapshot", "Graph-MARL")


def read_split(path: str, functions: list[str]) -> dict[int, np.ndarray]:
    days: dict[int, list[np.ndarray]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            day = int(row["day"])
            values = np.asarray([float(row[name]) for name in functions], dtype=np.float32)
            days.setdefault(day, []).append(values)
    if not days:
        return {}
    return {day: np.stack(rows) for day, rows in days.items()}


def summarize(records: list[dict]) -> dict:
    summary = {}
    for method in METHODS:
        method_rows = [row for row in records if row["method"] == method]
        # A day with no requests cannot measure provisioning performance. Keep
        # it in the day-level CSV, but omit it from aggregate metric means.
        active_rows = [row for row in method_rows
                       if float(row.get("workload_demand", 1.0)) > 1e-9]
        summary[method] = {
            metric: float(np.mean([row[metric] for row in active_rows]))
            if active_rows else float("nan")
            for metric in METRICS
        }
    return summary


def read_result_rows(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [{**row, "seed": int(row["seed"]), "test_day": int(row["test_day"]),
             **({"workload_demand": float(row["workload_demand"])}
                if row.get("workload_demand") not in (None, "") else {}),
             **{metric: float(row[metric]) for metric in METRICS}}
            for row in rows]


def write_rows_atomic(path: str, rows: list[dict]):
    if not rows:
        return
    temp_path = path + ".tmp"
    with open(temp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_path, path)


def write_json_atomic(path: str, payload: dict):
    temp_path = path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_path, path)


def run(args):
    with open(args.metadata, encoding="utf-8") as f:
        metadata = json.load(f)
    functions = metadata["functions"]
    edges = [] if args.no_graph_edges else [tuple(edge) for edge in metadata["graph_edges"]]
    train = read_split(args.train, functions)
    test = read_split(args.test, functions)
    if not train or not test:
        raise ValueError("training and held-out Azure 2021 files must both contain selected functions")

    train_days = sorted(train)
    test_days = sorted(test)
    expected_t = metadata["epochs_per_day"]
    if any(len(trace) != expected_t for trace in [*train.values(), *test.values()]):
        raise ValueError("trace day length does not match metadata epochs_per_day")
    train_total = np.concatenate([day.sum(axis=1) for day in train.values()])
    calibration = max(float(np.percentile(train_total, args.calibration_percentile)), 1e-9)
    scale = Config().C_max / calibration
    train = {day: trace * scale for day, trace in train.items()}
    test = {day: trace * scale for day, trace in test.items()}
    weights = np.maximum(np.concatenate(list(train.values())).mean(axis=0), 1e-6)
    weights /= weights.sum()
    schedule_rng = np.random.default_rng(args.schedule_seed)
    schedule = schedule_rng.choice(train_days, size=args.episodes)
    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else args.device

    os.makedirs(args.outdir, exist_ok=True)
    run_config = {
        "metadata": os.path.abspath(args.metadata),
        "train": os.path.abspath(args.train),
        "test": os.path.abspath(args.test),
        "episodes": args.episodes,
        "seeds": args.seeds,
        "lr": args.lr,
        "device": args.device,
        "eps_start": args.eps_start,
        "eps_end": args.eps_end,
        "target_sync": args.target_sync,
        "no_graph_edges": args.no_graph_edges,
        "calibration_percentile": args.calibration_percentile,
        "schedule_seed": args.schedule_seed,
        "result_schema_version": 2,
        "selected_app": metadata["selected_app"],
        "functions": functions,
        "train_days": train_days,
        "test_days": test_days,
        "graph_edges": edges,
        "graph_semantics": metadata.get("graph_semantics", "Unspecified coordination graph."),
        "graph_method": metadata.get("graph_method"),
        "evaluation_split": args.evaluation_split,
        "graph_reward_overrides": {
            "beta_r": args.graph_beta_r,
            "rho": args.graph_rho,
            "gamma": args.graph_gamma,
            "kappa": args.graph_kappa,
        },
    }
    run_config_path = os.path.join(args.outdir, "azure2021_run_config.json")
    checkpoint_path = os.path.join(args.outdir, "azure2021_checkpoint.json")
    if args.resume:
        if not os.path.isfile(run_config_path):
            raise ValueError("--resume requires azure2021_run_config.json from an earlier run")
        with open(run_config_path, encoding="utf-8") as f:
            saved_config = json.load(f)
        if saved_config != run_config:
            raise ValueError("resume settings differ from the saved run; use the original settings or a new output folder")
    else:
        existing_seed_files = [
            os.path.join(args.outdir, f"azure2021_seed_{seed:02d}.csv")
            for seed in range(args.seeds)
        ]
        if os.path.isfile(run_config_path) or any(os.path.exists(path) for path in existing_seed_files):
            raise FileExistsError("output folder already contains a checkpoint; use --resume or choose a new --outdir")
        write_json_atomic(run_config_path, run_config)

    records = []
    completed_seeds = []
    for seed in range(args.seeds):
        seed_path = os.path.join(args.outdir, f"azure2021_seed_{seed:02d}.csv")
        if os.path.isfile(seed_path):
            if not args.resume:
                raise FileExistsError(f"{seed_path} exists; use --resume to reuse it")
            seed_records = read_result_rows(seed_path)
            if not seed_records or any(row["seed"] != seed for row in seed_records):
                raise ValueError(f"invalid seed checkpoint: {seed_path}")
            records.extend(seed_records)
            completed_seeds.append(seed)
            print(f"seed {seed + 1}/{args.seeds} already saved; resuming past it",
                  flush=True)

    started = time.time()
    for seed in range(args.seeds):
        if seed in completed_seeds:
            continue
        seed_records = []
        cfg = Config(total_episodes=args.episodes, T=expected_t, seed=seed)
        graph_cfg = replace(
            cfg,
            beta_r=(args.graph_beta_r if args.graph_beta_r is not None else cfg.beta_r),
            rho=(args.graph_rho if args.graph_rho is not None else cfg.rho),
            gamma=(args.graph_gamma if args.graph_gamma is not None else cfg.gamma),
            kappa=(args.graph_kappa if args.graph_kappa is not None else cfg.kappa),
        )
        q_rng = np.random.default_rng(2000 + seed)
        graph_rng = np.random.default_rng(3000 + seed)
        q_agent = QAgent(cfg, q_rng)
        snapshot = SnapshotProvisioner(cfg)
        graph_agent = GraphMARL(len(functions), edges, seed=seed, lr=args.lr,
                                device=resolved_device)

        for episode, day in enumerate(schedule):
            service_trace = train[int(day)]
            aggregate = service_trace.sum(axis=1)
            rollout("RL", cfg, q_rng, aggregate, agent=q_agent, ep=episode,
                    snap=snapshot, train=True)
            epsilon = max(args.eps_end,
                          args.eps_start * (1 - episode / max(1, args.episodes)))
            graph_agent.train_episode(graph_cfg, service_trace, weights, epsilon, graph_rng)
            if (episode + 1) % args.target_sync == 0:
                graph_agent.sync_target()
            if ((episode + 1) % args.progress_every == 0
                    or episode + 1 == args.episodes):
                done_episodes = len(completed_seeds) * args.episodes + episode + 1
                remaining = args.seeds * args.episodes - done_episodes
                elapsed = time.time() - started
                eta = elapsed / max(done_episodes - len(completed_seeds) * args.episodes, 1) * remaining
                print(f"seed {seed + 1}/{args.seeds}, episode {episode + 1}/{args.episodes}; "
                      f"elapsed {elapsed:.1f}s, estimated remaining {eta / 3600:.2f}h",
                      flush=True)

        for day in test_days:
            service_trace = test[day]
            aggregate = service_trace.sum(axis=1)
            eval_seed = 40000 + seed * 100 + int(day)
            eval_methods = [
                ("Snapshot", rollout("Snapshot", cfg, np.random.default_rng(eval_seed),
                                     aggregate, snap=SnapshotProvisioner(cfg))),
                ("PID", rollout("PID", cfg, np.random.default_rng(eval_seed), aggregate,
                                 provisioner=PIDProvisioner(cfg))),
                ("RNN", rollout("RNN", cfg, np.random.default_rng(eval_seed), aggregate,
                                provisioner=RNNProvisioner(cfg, np.random.default_rng(eval_seed)))),
                ("RL-only", rollout("RL", cfg, np.random.default_rng(eval_seed), aggregate,
                                    agent=q_agent, ep=args.episodes, train=False)),
                ("RL-Snapshot", rollout("Hybrid", cfg, np.random.default_rng(eval_seed),
                                        aggregate, agent=q_agent, ep=args.episodes,
                                        snap=SnapshotProvisioner(cfg), train=False)),
                ("Graph-MARL", graph_agent.evaluate(graph_cfg, service_trace, weights,
                                                    np.random.default_rng(eval_seed))),
            ]
            for method, result in eval_methods:
                seed_records.append({"seed": seed, "test_day": int(day), "method": method,
                                     "workload_demand": float(service_trace.sum()),
                                     **{metric: float(result[metric]) for metric in METRICS}})
        seed_records.sort(key=lambda row: (row["test_day"], METHODS.index(row["method"])))
        write_rows_atomic(seed_path, seed_records)
        records.extend(seed_records)
        completed_seeds.append(seed)
        write_json_atomic(checkpoint_path, {
            "run_config": run_config,
            "completed_seeds": completed_seeds,
            "rows_saved": len(records),
            "partial_summary": summarize(records),
        })
        print(f"seed {seed + 1}/{args.seeds} saved ({time.time() - started:.1f}s)",
              flush=True)

    csv_path = os.path.join(args.outdir, "azure2021_comparison.csv")
    records.sort(key=lambda row: (row["seed"], row["test_day"], METHODS.index(row["method"])))
    write_rows_atomic(csv_path, records)
    summary = summarize(records)
    config = {
        "completed_seeds": completed_seeds,
        "data_source": metadata["source"],
        "episodes": args.episodes,
        "seeds": args.seeds,
        "training_days": train_days,
        "evaluation_days": test_days,
        "evaluation_split": args.evaluation_split,
        "heldout_days": test_days if args.evaluation_split == "test" else [],
        "epochs_per_day": expected_t,
        "seconds_per_epoch": metadata["seconds_per_epoch"],
        "selected_app": metadata["selected_app"],
        "functions": functions,
        "coordination_edges": edges,
        "graph_enabled": not args.no_graph_edges,
        "graph_semantics": ("Graph neighbor links disabled; self-information only."
                            if args.no_graph_edges else metadata.get(
                                "graph_semantics", "Unspecified coordination graph.")),
        "graph_method": None if args.no_graph_edges else metadata.get("graph_method"),
        "graph_reward_overrides": {
            "beta_r": args.graph_beta_r,
            "rho": args.graph_rho,
            "gamma": args.graph_gamma,
            "kappa": args.graph_kappa,
        },
        "graph_reward_effective": {
            "alpha": Config().alpha,
            "beta_r": args.graph_beta_r if args.graph_beta_r is not None else Config().beta_r,
            "gamma": args.graph_gamma if args.graph_gamma is not None else Config().gamma,
            "delta_r": Config().delta_r,
            "rho": args.graph_rho if args.graph_rho is not None else Config().rho,
            "kappa": args.graph_kappa if args.graph_kappa is not None else Config().kappa,
        },
        "device": resolved_device,
        "load_scale": scale,
        "load_scale_method": f"C_max / training aggregate p{args.calibration_percentile}; held-out data not used",
        "summary_aggregation": "Unweighted mean over seed/test-day rows with positive workload_demand; zero-demand days remain in the CSV but are excluded from summary and plots.",
        "summary": summary,
        "limitations": metadata["limitations"] + [
            "Train days are sampled with replacement for each training episode; held-out days remain separate.",
            "Every method uses the same aggregate workload trace on each held-out day; Graph-MARL additionally receives the per-function split.",
            "Reward, service capacity, latency, queueing, and cold-start outcomes come from the unchanged simulator.",
        ],
    }
    json_path = os.path.join(args.outdir, "azure2021_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    plot_path = os.path.join(args.outdir, "azure2021_comparison.png")
    plot_script = os.path.join(os.path.dirname(__file__), "plot_comparison.py")
    try:
        subprocess.run([sys.executable, plot_script, csv_path, plot_path], check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"CSV and JSON were saved; separate plot generation failed: {exc}",
              flush=True)
    print(json.dumps(summary, indent=2))
    print(f"Wrote {csv_path}, {json_path}, and {plot_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", default="data/azure2021/azure2021_trace_metadata.json")
    parser.add_argument("--train", default="data/azure2021/azure2021_train.csv")
    parser.add_argument("--test", default="data/azure2021/azure2021_test.csv")
    parser.add_argument("--outdir", default="data/azure2021-results")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--eps-start", type=float, default=0.9)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--target-sync", type=int, default=20)
    parser.add_argument("--graph-beta-r", type=float, default=None,
                        help="Graph-MARL cold-start penalty override; default uses paper coefficient")
    parser.add_argument("--graph-rho", type=float, default=None,
                        help="Graph-MARL throughput reward override; default uses paper coefficient")
    parser.add_argument("--graph-gamma", type=float, default=None,
                        help="Graph-MARL over-provision penalty override; default uses paper coefficient")
    parser.add_argument("--graph-kappa", type=float, default=None,
                        help="Graph-MARL utilization reward override; default uses paper coefficient")
    parser.add_argument("--evaluation-split", choices=("validation", "test"), default="test",
                        help="label whether --test points to validation data or final held-out data")
    parser.add_argument("--no-graph-edges", action="store_true",
                        help="ablation: train/evaluate with graph neighbor links disabled")
    parser.add_argument("--calibration-percentile", type=int, default=95)
    parser.add_argument("--schedule-seed", type=int, default=771)
    parser.add_argument("--progress-every", type=int, default=500,
                        help="print progress every N training episodes")
    parser.add_argument("--resume", action="store_true",
                        help="reuse completed seed CSVs in this output folder")
    args = parser.parse_args()
    if args.episodes < 1 or args.seeds < 1:
        parser.error("episodes and seeds must be positive")
    if args.progress_every < 1:
        parser.error("progress-every must be positive")
    if not 50 <= args.calibration_percentile <= 100:
        parser.error("calibration percentile must be between 50 and 100")
    run(args)


if __name__ == "__main__":
    main()
