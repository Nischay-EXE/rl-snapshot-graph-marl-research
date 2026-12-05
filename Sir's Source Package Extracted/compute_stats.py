"""Summary statistics table from the main aggregate results."""
import argparse
import numpy as np
from simulator import METHODS, WORKLOADS

METRICS = [("cold_rate", "Cold-start %", True), ("latency", "Latency ms", True),
           ("latency_p99", "P99 lat ms", True), ("throughput", "Throughput %", False),
           ("utilization", "Utilization %", False), ("f1", "F1 %", False),
           ("queue", "Queue len", True)]


def per_seed(agg, m, k):
    return np.mean(np.stack([np.array(agg[m][w][k]) for w in WORKLOADS], 0), 0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    agg = np.load(f"data/aggregate_{a.tag}.npz", allow_pickle=True)["agg"][0]
    n = len(agg["RL"]["bursty"]["latency"])
    print(f"# main results — {n} seeds x 3 workloads x 40 rollouts "
          f"= {n*3*40} runs/method\n")
    header = f"{'Metric':14s} " + " ".join(f"{m:>10s}" for m in
                                           ["Snapshot", "PID", "RNN", "RL", "Hybrid"])
    print(header); print("-" * len(header))
    for k, lab, cost in METRICS:
        means = {m: np.mean(per_seed(agg, m, k)) for m in METHODS}
        stds = {m: np.std(per_seed(agg, m, k)) for m in METHODS}
        best = min(means, key=means.get) if cost else max(means, key=means.get)
        row = f"{lab:14s} "
        for m in METHODS:
            star = "*" if m == best else " "
            row += f"{means[m]:6.1f}±{stds[m]:3.1f}{star}"
        print(row)
    print("\n(* = best method for that metric)")

    # dominance check
    print("\nHybrid best-or-tied on every metric?")
    for k, lab, cost in METRICS:
        means = {m: np.mean(per_seed(agg, m, k)) for m in METHODS}
        hyb = means["Hybrid"]
        others = [means[m] for m in METHODS if m != "Hybrid"]
        ok = (hyb <= min(others) + 0.5) if cost else (hyb >= max(others) - 0.5)
        print(f"  {lab:14s}: {'YES' if ok else 'NO '}  (hybrid={hyb:.1f}, "
              f"best-other={min(others) if cost else max(others):.1f})")


if __name__ == "__main__":
    main()
