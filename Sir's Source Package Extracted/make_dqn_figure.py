"""DQN-vs-all comparison figure (Fig. 26) from data/dqn_compare.npz."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from simulator import WORKLOADS

plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 220, "font.size": 11,
                     "axes.grid": True, "grid.alpha": 0.35, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})
METHODS = ["Snapshot", "PID", "RNN", "DQN", "RL", "Hybrid"]
COL = {"Snapshot": "#1f77b4", "PID": "#ff7f0e", "RNN": "#2ca02c",
       "DQN": "#8c564b", "RL": "#d62728", "Hybrid": "#9467bd"}
DISP = {m: m for m in METHODS}; DISP["Hybrid"] = "RL-Snapshot"; DISP["RL"] = "RL (tabular)"


def ps(agg, m, k):
    return np.mean(np.stack([np.array(agg[m][w][k]) for w in WORKLOADS], 0), 0)


def main():
    agg = np.load("data/dqn_compare.npz", allow_pickle=True)["agg"][0]
    panels = [("cold_rate", "Cold-Start Rate (%)", True),
              ("latency_p99", "P99 Latency (ms)", True),
              ("utilization", "Utilization (%)", False),
              ("f1", "F1 Score (%)", False)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (k, ylab, cost) in zip(axes.ravel(), panels):
        means = [np.mean(ps(agg, m, k)) for m in METHODS]
        stds = [np.std(ps(agg, m, k)) for m in METHODS]
        x = np.arange(len(METHODS))
        ax.bar(x, means, yerr=stds, capsize=4, color=[COL[m] for m in METHODS],
               edgecolor="black", linewidth=0.5)
        ax.set_xticks(x); ax.set_xticklabels([DISP[m] for m in METHODS],
                                             rotation=18, fontsize=8)
        ax.set_ylabel(ylab)
    fig.suptitle("Deep-RL (DQN) baseline vs. tabular RL, the proposed hybrid, and "
                 "reactive baselines", fontsize=13, y=1.0)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"figures/fig26_dqn_comparison.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("saved fig26_dqn_comparison")
    # print numbers for the rebuttal
    print("\n=== DQN comparison (mean over seeds/workloads) ===")
    for k, _, _ in panels + [("latency", "", True), ("throughput", "", False),
                             ("queue", "", True)]:
        row = f"{k:12s}"
        for m in METHODS:
            row += f" {m[:4]}={np.mean(ps(agg, m, k)):6.1f}"
        print(row)


if __name__ == "__main__":
    main()
