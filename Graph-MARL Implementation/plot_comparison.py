"""Recreate the key-metric box plots from a comparison CSV."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv_path")
    p.add_argument("output_png")
    args = p.parse_args()
    with open(args.csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # Exclude zero-demand days: their latency and rate metrics do not describe
    # provisioning performance. Keep these rows in the CSV for transparency.
    rows = [r for r in rows
            if float(r.get("workload_demand", "1") or 0) > 1e-9]
    preferred = ("Snapshot", "PID", "RNN", "RL-only", "RL-Snapshot", "Graph-MARL")
    present = {r["method"] for r in rows}
    methods = tuple(m for m in preferred if m in present)
    metrics = ("latency", "latency_p99", "cold_rate", "throughput", "utilization", "f1", "queue")
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, metric in zip(axes.flat, metrics):
        vals = [[float(r[metric]) for r in rows if r["method"] == method]
                for method in methods]
        ax.boxplot(vals, tick_labels=methods, showfliers=False)
        ax.set_title(metric.replace("_", " "))
        ax.tick_params(axis="x", rotation=15)
    for ax in axes.flat[len(metrics):]:
        ax.set_visible(False)
    fig.tight_layout()
    out = Path(args.output_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
