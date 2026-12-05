"""
Regenerate every result figure of the RL-Snapshot paper WITH the proposed
Hybrid (RL + Snapshot) method included, plus the new ablation / sensitivity
figures for Sections 4.2.6, 4.2.7 and 4.2.11.

Usage:  python make_figures.py --tag main
"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from simulator import METHODS, METHOD_COLORS, WORKLOADS

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 220, "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.35, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "DejaVu Sans",
})

METRICS = ["latency", "latency_p50", "latency_p90", "latency_p99",
           "cold_rate", "throughput", "utilization", "f1", "queue"]
WL_LABEL = {"bursty": "Bursty", "periodic": "Periodic", "mixed": "Mixed"}
# display name for the hybrid so it reads as the proposed method
DISP = {m: m for m in METHODS}
DISP["Hybrid"] = "RL-Snapshot"

FIGDIR = "figures"


def col(m):      return METHOD_COLORS[m]
def load(tag):   return np.load(f"data/aggregate_{tag}.npz", allow_pickle=True)["agg"][0]
def load_conv(tag):
    p = f"data/convergence_{tag}.npz"
    return dict(np.load(p)) if os.path.exists(p) else None


def per_seed_over_workloads(agg, method, metric):
    """Return array (n_seeds,) of each seed's value averaged across workloads."""
    stacks = [np.array(agg[method][w][metric]) for w in WORKLOADS]
    return np.mean(np.stack(stacks, 0), 0)


def save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{FIGDIR}/{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("  saved", name)


# --------------------------------------------------------------------------- #
#  Composite score & ranking helpers                                          #
# --------------------------------------------------------------------------- #
COST = {"latency", "cold_rate", "queue", "latency_p99"}     # lower is better
SCORE_METRICS = ["latency", "cold_rate", "throughput", "utilization", "f1"]


def composite_per_seed(agg):
    """Composite score per method per seed (arbitrary units, higher=better)."""
    # build per-seed, per-metric matrices averaged across workloads
    data = {m: {k: per_seed_over_workloads(agg, m, k) for k in SCORE_METRICS}
            for m in METHODS}
    n = len(next(iter(data["RL"].values())))
    # normalise each metric across methods per seed to [0,1]
    scores = {m: np.zeros(n) for m in METHODS}
    for k in SCORE_METRICS:
        mat = np.stack([data[m][k] for m in METHODS], 0)      # methods x seeds
        lo, hi = mat.min(0), mat.max(0)
        rng = np.where(hi - lo < 1e-9, 1.0, hi - lo)
        norm = (mat - lo) / rng
        if k in COST:
            norm = 1.0 - norm
        for i, m in enumerate(METHODS):
            scores[m] += norm[i]
    for m in METHODS:
        scores[m] = 100.0 * scores[m] / len(SCORE_METRICS)
    return scores


# --------------------------------------------------------------------------- #
#  FIG 1 : composite score bar                                                #
# --------------------------------------------------------------------------- #
def fig_composite(agg):
    sc = composite_per_seed(agg)
    means = [np.mean(sc[m]) for m in METHODS]
    stds = [np.std(sc[m]) for m in METHODS]
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    x = np.arange(len(METHODS))
    ax.bar(x, means, yerr=stds, capsize=5,
           color=[col(m) for m in METHODS], edgecolor="black", linewidth=0.6)
    ax.set_xticks(x); ax.set_xticklabels([DISP[m] for m in METHODS], rotation=12)
    ax.set_ylabel("Composite Score (a.u.)"); ax.set_xlabel("Scaling Method")
    ax.set_title("Comparative Composite Score Performance")
    save(fig, "fig01_composite_score")


# --------------------------------------------------------------------------- #
#  FIG 2 : ranking frequency (stacked)                                        #
# --------------------------------------------------------------------------- #
def fig_ranking(agg):
    # for every (seed, workload, metric) rank methods 1..5 (1=best)
    n_seed = len(agg["RL"]["bursty"]["latency"])
    counts = {m: np.zeros(len(METHODS)) for m in METHODS}      # rank1..5
    for w in WORKLOADS:
        for k in SCORE_METRICS:
            arr = {m: np.array(agg[m][w][k]) for m in METHODS}
            for s in range(n_seed):
                vals = np.array([arr[m][s] for m in METHODS])
                order = vals.argsort()
                if k not in COST:
                    order = order[::-1]                        # higher better
                for rank, idx in enumerate(order):
                    counts[METHODS[idx]][rank] += 1
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    x = np.arange(len(METHODS))
    rank_colors = ["#2ca02c", "#1f77b4", "#9467bd", "#ff7f0e", "#d62728"]
    bottom = np.zeros(len(METHODS))
    for r in range(len(METHODS)):
        vals = [counts[m][r] for m in METHODS]
        ax.bar(x, vals, bottom=bottom, color=rank_colors[r],
               edgecolor="white", linewidth=0.5, label=f"Rank {r+1}")
        bottom += vals
    ax.set_xticks(x); ax.set_xticklabels([DISP[m] for m in METHODS], rotation=12)
    ax.set_ylabel("Frequency (count)"); ax.set_xlabel("Scaling Method")
    ax.set_title("Comparative Ranking-Frequency Performance", pad=34)
    ax.legend(ncol=5, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    save(fig, "fig02_ranking_frequency")


# --------------------------------------------------------------------------- #
#  Workload-profile line figures (3, 6, 8)                                     #
# --------------------------------------------------------------------------- #
def fig_by_workload(agg, metric, ylabel, title, name):
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x = np.arange(len(WORKLOADS))
    for m in METHODS:
        y = [np.mean(agg[m][w][metric]) for w in WORKLOADS]
        e = [np.std(agg[m][w][metric]) for w in WORKLOADS]
        ax.errorbar(x, y, yerr=e, marker="o", capsize=3, lw=2,
                    color=col(m), label=DISP[m])
    ax.set_xticks(x); ax.set_xticklabels([WL_LABEL[w] for w in WORKLOADS])
    ax.set_xlabel("Workload Profile"); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(fontsize=8)
    save(fig, name)


# --------------------------------------------------------------------------- #
#  FIG 4 : response-time percentiles grouped bar                              #
# --------------------------------------------------------------------------- #
def fig_percentiles(agg):
    percs = [("latency_p50", "P50"), ("latency_p90", "P90"), ("latency_p99", "P99")]
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    x = np.arange(len(METHODS)); w = 0.26
    pcol = ["#2ca02c", "#1f77b4", "#d62728"]
    for i, (mk, lab) in enumerate(percs):
        y = [np.mean(per_seed_over_workloads(agg, m, mk)) for m in METHODS]
        ax.bar(x + (i - 1) * w, y, w, label=lab, color=pcol[i],
               edgecolor="black", linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels([DISP[m] for m in METHODS], rotation=12)
    ax.set_ylabel("Latency (ms/request)"); ax.set_xlabel("Scaling Method")
    ax.set_title("Response-Time Percentile Comparison"); ax.legend(title="Percentile")
    save(fig, "fig04_response_percentiles")


# --------------------------------------------------------------------------- #
#  Aggregate bar figures (9, 10, 13)                                          #
# --------------------------------------------------------------------------- #
def fig_agg_bar(agg, metric, ylabel, title, name):
    means = [np.mean(per_seed_over_workloads(agg, m, metric)) for m in METHODS]
    stds = [np.std(per_seed_over_workloads(agg, m, metric)) for m in METHODS]
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    x = np.arange(len(METHODS))
    ax.bar(x, means, yerr=stds, capsize=5, color=[col(m) for m in METHODS],
           edgecolor="black", linewidth=0.6)
    ax.set_xticks(x); ax.set_xticklabels([DISP[m] for m in METHODS], rotation=12)
    ax.set_ylabel(ylabel); ax.set_xlabel("Scaling Method"); ax.set_title(title)
    save(fig, name)


# --------------------------------------------------------------------------- #
#  Convergence figures (5, 7, 11, 12)                                          #
# --------------------------------------------------------------------------- #
def _ema(y, a=0.35):
    out = np.array(y, dtype=float).copy()
    for i in range(1, len(out)):
        out[i] = a * out[i] + (1 - a) * out[i - 1]
    return out


def fig_convergence(conv, agg, metric, ylabel, title, name, better_high=False):
    if conv is None:
        return
    ep = conv["episode"]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for lab, disp, c in (("rl", "RL", METHOD_COLORS["RL"]),
                         ("hybrid", "RL-Snapshot", METHOD_COLORS["Hybrid"])):
        mu = _ema(conv[f"{lab}_{metric}_mean"]); sd = _ema(conv[f"{lab}_{metric}_std"])
        ax.plot(ep, mu, color=c, lw=2, label=f"{disp} mean")
        ax.fill_between(ep, mu - sd, mu + sd, color=c, alpha=0.18)
    # baselines as horizontal reference lines (their converged mean)
    for m, style in (("Snapshot", (0, (5, 2))), ("PID", (0, (1, 1))),
                     ("RNN", (0, (3, 1, 1, 1)))):
        base = np.mean(per_seed_over_workloads(agg, m, metric))
        ax.axhline(base, color=col(m), ls=style, lw=1.6, label=f"{m} baseline")
    ax.set_xlabel("Training Episode"); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(fontsize=8, ncol=2)
    save(fig, name)


# --------------------------------------------------------------------------- #
#  FIG 14 / 16 : heatmaps                                                      #
# --------------------------------------------------------------------------- #
def normalized_metric_matrix(agg, metrics):
    """methods x metrics, each metric normalised to [0,1] with 1 = best."""
    M = np.zeros((len(METHODS), len(metrics)))
    for j, k in enumerate(metrics):
        vals = np.array([np.mean(per_seed_over_workloads(agg, m, k)) for m in METHODS])
        lo, hi = vals.min(), vals.max()
        norm = (vals - lo) / (hi - lo + 1e-9)
        if k in COST:
            norm = 1.0 - norm
        M[:, j] = norm
    return M


def fig_heatmap(agg):
    metrics = ["latency", "cold_rate", "utilization", "throughput", "f1"]
    labels = ["Latency", "Cold-Start", "Utilization", "Throughput", "F1"]
    M = normalized_metric_matrix(agg, metrics).T                # metrics x methods
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    im = ax.imshow(M, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels([DISP[m] for m in METHODS], rotation=15)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(METHODS)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Normalized score (1 = best)")
    ax.set_title("Normalized Multi-Metric Performance Heatmap"); ax.grid(False)
    save(fig, "fig14_multimetric_heatmap")


def fig_detailed_heatmap(agg):
    metrics = ["latency", "latency_p90", "latency_p99", "cold_rate",
               "throughput", "utilization", "f1", "queue"]
    labels = ["Latency", "Lat P90", "Lat P99", "Cold-Start",
              "Throughput", "Utilization", "F1", "Queue"]
    M = normalized_metric_matrix(agg, metrics)                  # methods x metrics
    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    im = ax.imshow(M, aspect="auto", cmap="Greens", vmin=0, vmax=1)
    ax.set_yticks(range(len(METHODS)))
    ax.set_yticklabels([DISP[m] for m in METHODS])
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=25)
    for i in range(len(METHODS)):
        for j in range(len(labels)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
    fig.colorbar(im, ax=ax, label="Normalized score (1 = best)")
    ax.set_title("Detailed Comparative Metric-Level Heatmap"); ax.grid(False)
    save(fig, "fig16_detailed_heatmap")


# --------------------------------------------------------------------------- #
#  FIG 15 : radar                                                              #
# --------------------------------------------------------------------------- #
def fig_radar(agg):
    metrics = ["latency", "cold_rate", "utilization", "throughput", "f1"]
    labels = ["Latency", "Cold-Start", "Utilization", "Throughput", "F1"]
    M = normalized_metric_matrix(agg, metrics)                  # methods x metrics
    ang = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    ang += ang[:1]
    fig, ax = plt.subplots(figsize=(6.2, 6.2), subplot_kw=dict(polar=True))
    for i, m in enumerate(METHODS):
        vals = M[i].tolist(); vals += vals[:1]
        ax.plot(ang, vals, color=col(m), lw=2, label=DISP[m])
        ax.fill(ang, vals, color=col(m), alpha=0.08)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1); ax.set_title("Radar-Based Comparative Performance", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12), fontsize=8)
    save(fig, "fig15_radar")


# --------------------------------------------------------------------------- #
#  FIG 17 : stability (coefficient of variation)                               #
# --------------------------------------------------------------------------- #
def fig_stability(agg):
    cvs = [("latency", "Latency CV"), ("cold_rate", "Cold-Start CV"),
           ("utilization", "Utilization CV"), ("throughput", "Throughput CV")]
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    x = np.arange(len(cvs)); w = 0.15
    for i, m in enumerate(METHODS):
        y = []
        for mk, _ in cvs:
            arr = per_seed_over_workloads(agg, m, mk)
            y.append(np.std(arr) / (abs(np.mean(arr)) + 1e-9))
        ax.bar(x + (i - 2) * w, y, w, color=col(m), label=DISP[m],
               edgecolor="black", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels([c[1] for c in cvs])
    ax.set_ylabel("Coefficient of Variation"); ax.set_xlabel("Metric")
    ax.set_title("Stability Analysis (Coefficient of Variation)", pad=30)
    ax.legend(fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    save(fig, "fig17_stability_cv")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    agg = load(args.tag)
    conv = load_conv(args.tag)

    print("Generating main result figures...")
    fig_composite(agg)                                                    # 1
    fig_ranking(agg)                                                      # 2
    fig_by_workload(agg, "latency", "Latency (ms/request)",
                    "Latency Comparison Under Different Workload Patterns",
                    "fig03_latency_by_workload")                          # 3
    fig_percentiles(agg)                                                  # 4
    fig_convergence(conv, agg, "latency", "Latency (ms/request)",
                    "Learning Convergence for Latency Minimization",
                    "fig05_convergence_latency")                          # 5
    fig_by_workload(agg, "cold_rate", "Cold-Start Rate (%)",
                    "Cold-Start Rate Comparison Across Workload Profiles",
                    "fig06_coldstart_by_workload")                        # 6
    fig_convergence(conv, agg, "cold_rate", "Cold-Start Rate (%)",
                    "Learning Convergence for Cold-Start Mitigation",
                    "fig07_convergence_coldstart")                        # 7
    fig_by_workload(agg, "throughput", "Throughput (%)",
                    "Throughput Comparison Under Varying Workload Conditions",
                    "fig08_throughput_by_workload")                       # 8
    fig_agg_bar(agg, "throughput", "Throughput (%)",
                "Mean Throughput and Stability Comparison",
                "fig09_throughput_bar")                                   # 9
    fig_agg_bar(agg, "utilization", "Utilization (%)",
                "Resource-Utilization Efficiency Comparison",
                "fig10_utilization_bar")                                  # 10
    fig_convergence(conv, agg, "utilization", "Utilization (%)",
                    "Learning Convergence for Resource-Utilization Optimization",
                    "fig11_convergence_utilization")                      # 11
    fig_convergence(conv, agg, "f1", "F1 Score (%)",
                    "Learning Convergence for Decision-Accuracy Improvement",
                    "fig12_convergence_f1")                               # 12
    fig_agg_bar(agg, "f1", "F1 Score (%)",
                "F1-Score Comparison Across Workloads and Seeds",
                "fig13_f1_bar")                                           # 13
    fig_heatmap(agg)                                                      # 14
    fig_radar(agg)                                                        # 15
    fig_detailed_heatmap(agg)                                             # 16
    fig_stability(agg)                                                    # 17
    print("Main figures done.")


if __name__ == "__main__":
    main()
