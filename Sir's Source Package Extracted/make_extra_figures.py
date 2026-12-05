"""
Figures for the new / expanded sections:
  fig18  Fusion-weight sensitivity      (Section 4.2.6)
  fig19  Reward-coefficient sensitivity (Section 4.2.7)
  fig20  Fusion-weight ablation         (Section 4.2.11)
  fig21  Provisioning-trace overlay     (robustness, qualitative)
  fig22  Utilisation-cold-start trade-off / Pareto (robustness)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from simulator import (Config, METHODS, METHOD_COLORS, WORKLOADS,
                       generate_workload, rollout, QAgent, SnapshotProvisioner,
                       PIDProvisioner, RNNProvisioner, step_metrics, discretize,
                       ACTIONS)

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 220, "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.35, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "DejaVu Sans",
})
FIGDIR = "figures"
DISP = {m: m for m in METHODS}; DISP["Hybrid"] = "RL-Snapshot"


def save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{FIGDIR}/{name}.{ext}", bbox_inches="tight")
    plt.close(fig); print("  saved", name)


# --------------------------------------------------------------------------- #
#  FIG 18 : fusion-weight sensitivity                                          #
# --------------------------------------------------------------------------- #
def fig_fusion_sensitivity():
    f = np.load("data/fusion_sensitivity.npz")
    w1 = f["w1_grid"]
    panels = [("cold_rate", "Cold-Start Rate (%)", True),
              ("latency_p99", "P99 Latency (ms)", True),
              ("utilization", "Utilization (%)", False),
              ("f1", "F1 Score (%)", False)]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.6))
    for ax, (mk, ylab, cost) in zip(axes.ravel(), panels):
        mu, sd = f[f"{mk}_mean"], f[f"{mk}_std"]
        ax.plot(w1, mu, "-o", color="#9467bd", lw=2)
        ax.fill_between(w1, mu - sd, mu + sd, color="#9467bd", alpha=0.18)
        # mark optimum and adaptive operating point
        best = np.argmin(mu) if cost else np.argmax(mu)
        ax.scatter([w1[best]], [mu[best]], color="#d62728", zorder=5, s=70,
                   label=f"optimum (w1={w1[best]:.1f})")
        ax.axvline(0.9, color="green", ls="--", lw=1.5, label="adaptive (w1$\\to$0.9)")
        ax.set_xlabel("RL fusion weight $w_1$  ($w_2 = 1-w_1$)")
        ax.set_ylabel(ylab); ax.legend(fontsize=8)
    axes[0, 0].set_title("Snapshot-heavy  $\\leftarrow$          $\\rightarrow$  RL-heavy",
                         fontsize=9, color="gray")
    fig.suptitle("Sensitivity of RL-Snapshot to the Fusion Weight $w_1$",
                 fontsize=13, y=1.0)
    fig.tight_layout()
    save(fig, "fig18_fusion_weight_sensitivity")


# --------------------------------------------------------------------------- #
#  FIG 19 : reward-coefficient sensitivity                                     #
# --------------------------------------------------------------------------- #
# fixed reference ranges to build a comparable "policy quality" composite
_REF = {"cold_rate": (0.0, 20.0, True), "latency": (48.0, 56.0, True),
        "utilization": (60.0, 92.0, False), "f1": (70.0, 95.0, False)}


def _composite(d, c, mk_stat="mean"):
    """Composite policy-quality (0-100, higher=better) per factor for coeff c."""
    parts = []
    for mk, (lo, hi, cost) in _REF.items():
        v = d[f"{c}__{mk}_{mk_stat}"]
        n = np.clip((v - lo) / (hi - lo), 0, 1)
        if cost:
            n = 1 - n
        parts.append(n)
    return 100.0 * np.mean(parts, axis=0)


def fig_reward_sensitivity():
    d = np.load("data/reward_sensitivity.npz", allow_pickle=True)["data"][0]
    coeffs, labels = d["coeffs"], d["coeff_labels"]
    factors = d["factors"]
    CR, UT = "#d62728", "#1f77b4"        # cold-start (red) / utilisation (blue)
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.8))
    for ax, c, lab in zip(axes.ravel(), coeffs, labels):
        ax2 = ax.twinx()
        cmu, csd = d[f"{c}__cold_rate_mean"], d[f"{c}__cold_rate_std"]
        umu, usd = d[f"{c}__utilization_mean"], d[f"{c}__utilization_std"]
        ax.plot(factors, cmu, "-o", color=CR, lw=2, label="Cold-start")
        ax.fill_between(factors, cmu - csd, cmu + csd, color=CR, alpha=0.15)
        ax2.plot(factors, umu, "-s", color=UT, lw=2, label="Utilization")
        ax2.fill_between(factors, umu - usd, umu + usd, color=UT, alpha=0.12)
        ax.set_xscale("log", base=2)
        ax.set_xticks(factors); ax.set_xticklabels([f"{x:g}x" for x in factors],
                                                   fontsize=8)
        ax.axvline(1.0, color="gray", ls=":", lw=1.2)
        ax.set_title(lab, fontsize=10.5); ax.set_xlabel("coefficient multiplier",
                                                        fontsize=9)
        ax.set_ylabel("Cold-start (%)", color=CR, fontsize=9)
        ax2.set_ylabel("Utilization (%)", color=UT, fontsize=9)
        ax.tick_params(axis="y", labelcolor=CR, labelsize=8)
        ax2.tick_params(axis="y", labelcolor=UT, labelsize=8)
        ax.grid(alpha=0.2); ax2.grid(False)
    fig.suptitle("Sensitivity of the Learned Hybrid Policy to the Reward "
                 "Coefficients (Eq. 14)  —  cold-start (red) vs. utilisation (blue); "
                 "dotted line = baseline (1×)", fontsize=12, y=1.02)
    fig.tight_layout()
    save(fig, "fig19_reward_coefficient_sensitivity")


# --------------------------------------------------------------------------- #
#  FIG 20 : fusion-weight ablation                                             #
# --------------------------------------------------------------------------- #
def fig_ablation():
    a = np.load("data/ablation.npz", allow_pickle=True)["data"][0]
    cases = a["cases"]; res = a["res"]
    ccol = ["#8c564b", "#17becf", "#9467bd"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # panel A: QoS costs -- cold-start (left axis) and P99 latency (right axis)
    axr = ax1.twinx(); w = 0.25; xc = np.arange(2)
    for i, c in enumerate(cases):
        ax1.bar(0 + (i - 1) * w, np.mean(res[c]["cold_rate"]), w,
                yerr=np.std(res[c]["cold_rate"]), capsize=4, color=ccol[i],
                edgecolor="black", linewidth=0.4, label=c)
        axr.bar(1 + (i - 1) * w, np.mean(res[c]["latency_p99"]), w,
                yerr=np.std(res[c]["latency_p99"]), capsize=4, color=ccol[i],
                edgecolor="black", linewidth=0.4)
    ax1.set_xticks(xc); ax1.set_xticklabels(["Cold-Start (%)", "P99 Latency (ms)"])
    ax1.set_ylabel("Cold-Start Rate (%)"); axr.set_ylabel("P99 Latency (ms)")
    axr.set_ylim(45, max(np.mean(res[c]["latency_p99"]) for c in cases) + 6)
    axr.grid(False)
    ax1.set_title("QoS Cost Metrics (lower = better)"); ax1.legend(fontsize=8)

    # panel B: efficiency (%)
    groupsB = [("throughput", "Throughput"), ("utilization", "Utilization"),
               ("f1", "F1 Score")]
    x = np.arange(len(groupsB))
    for i, c in enumerate(cases):
        y = [np.mean(res[c][mk]) for mk, _ in groupsB]
        e = [np.std(res[c][mk]) for mk, _ in groupsB]
        ax2.bar(x + (i - 1) * w, y, w, yerr=e, capsize=4, color=ccol[i],
                edgecolor="black", linewidth=0.4, label=c)
    ax2.set_xticks(x); ax2.set_xticklabels([g[1] for g in groupsB])
    ax2.set_ylim(70, 102); ax2.set_ylabel("%")
    ax2.set_title("Efficiency Metrics (higher = better)"); ax2.legend(fontsize=8)
    fig.suptitle("Ablation: Sensitivity of RL-Snapshot to the Fusion-Weight "
                 "Configuration", fontsize=13, y=1.02)
    fig.tight_layout()
    save(fig, "fig20_fusion_weight_ablation")

    # companion: adaptive-case convergence
    p = "data/ablation_conv.npz"
    if os.path.exists(p):
        c = dict(np.load(p))
        ep = c["episode"]
        fig, ax = plt.subplots(figsize=(7.2, 4.2))

        def ema(y, al=0.35):
            o = np.array(y, float).copy()
            for i in range(1, len(o)):
                o[i] = al * o[i] + (1 - al) * o[i - 1]
            return o
        mu, sd = ema(c["cold_rate_mean"]), ema(c["cold_rate_std"])
        ax.plot(ep, mu, color="#9467bd", lw=2, label="Adaptive hybrid (mean)")
        ax.fill_between(ep, mu - sd, mu + sd, color="#9467bd", alpha=0.18)
        ax.set_xlabel("Training Episode"); ax.set_ylabel("Cold-Start Rate (%)")
        ax.set_title("Adaptive-Weight RL-Snapshot: Cold-Start Convergence (Ablation)")
        ax.legend(fontsize=9)
        save(fig, "fig20b_ablation_convergence")


# --------------------------------------------------------------------------- #
#  FIG 21 : provisioning-trace overlay (qualitative)                           #
# --------------------------------------------------------------------------- #
def _trace_capacity(method, cfg, rng, demand, agent, snap, provisioner=None):
    """Replay one episode recording the per-epoch provisioned capacity."""
    T = len(demand); C_prev = 6.0; Q_prev = 0.0
    snap.reset()
    if provisioner is not None:
        provisioner.reset()
    caps = []
    state = discretize(0, 0, 0, 0.6)
    d_est = 6.0; d_obs_prev = 6.0; h = 1.15
    ep = cfg.total_episodes
    for t in range(T):
        D_now = demand[t]; d_obs = demand[t - 1] if t > 0 else demand[0]
        c_snap = snap.decide(d_obs, Q_prev)
        if method == "Snapshot":
            C_now = c_snap
        elif method in ("PID", "RNN"):
            C_now = provisioner.decide(d_obs, Q_prev)
        else:
            d_est = 0.6 * d_obs + 0.4 * d_est
            d_pred = max(1.0, d_est + 0.8 * (d_obs - d_obs_prev))
            a = int(np.argmax(agent.Q[state]))
            h = float(np.clip(h + ACTIONS[a] * 0.06, 0.92, 1.7))
            c_rl = float(np.clip(round(d_pred * h), cfg.C_min, cfg.C_max))
            w1 = min(cfg.w1_cap, ep / max(1, cfg.total_episodes))
            C_now = c_rl if method == "RL" else float(
                np.clip(round(w1 * c_rl + (1 - w1) * c_snap), cfg.C_min, cfg.C_max))
        m = step_metrics(C_prev, C_now, D_now, Q_prev, cfg)
        gap = D_now - C_now; qp = m["Q_now"] / (C_now + 1)
        spike = 1 if (t > 0 and D_now > 1.3 * demand[t - 1]) else 0
        state = discretize(gap, qp, spike, min(C_now, D_now) / (C_now + 1e-9))
        caps.append(C_now); C_prev, Q_prev = C_now, m["Q_now"]; d_obs_prev = d_obs
    return np.array(caps)


def fig_trace():
    cfg = Config(total_episodes=5000, seed=0)
    rng = np.random.default_rng(123)
    agent = QAgent(cfg, rng); snap = SnapshotProvisioner(cfg)
    for ep in range(cfg.total_episodes):
        wl = generate_workload("mixed", cfg.T, rng)
        rollout("RL", cfg, rng, wl, agent=agent, ep=ep, snap=snap, train=True)
    demand = generate_workload("bursty", cfg.T, np.random.default_rng(77))
    pid = PIDProvisioner(cfg); rnn = RNNProvisioner(cfg, np.random.default_rng(5))
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.fill_between(range(len(demand)), demand, color="gray", alpha=0.25,
                    label="Demand $D_t$", zorder=0)
    for method, prov in (("Snapshot", None), ("PID", pid), ("RNN", rnn),
                         ("RL", None), ("Hybrid", None)):
        caps = _trace_capacity(method, cfg, np.random.default_rng(9), demand,
                               agent, snap, prov)
        lw = 2.4 if method == "Hybrid" else 1.3
        z = 6 if method == "Hybrid" else 3
        ax.plot(caps, color=METHOD_COLORS[method], lw=lw, label=DISP[method], zorder=z)
    ax.set_xlabel("Decision Epoch"); ax.set_ylabel("Containers")
    ax.set_title("Provisioned Capacity vs. Demand on a Bursty Workload")
    ax.legend(fontsize=8, ncol=3, loc="upper right")
    save(fig, "fig21_provisioning_trace")


# --------------------------------------------------------------------------- #
#  FIG 22 : utilisation-cold-start trade-off (Pareto)                          #
# --------------------------------------------------------------------------- #
def fig_tradeoff(tag="main"):
    agg = np.load(f"data/aggregate_{tag}.npz", allow_pickle=True)["agg"][0]
    def ps(m, k):   # per-seed value averaged over workloads
        return np.mean(np.stack([np.array(agg[m][w][k]) for w in WORKLOADS], 0), 0)
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for m in METHODS:
        us, cs = np.mean(ps(m, "utilization")), np.mean(ps(m, "cold_rate"))
        ue, ce = np.std(ps(m, "utilization")), np.std(ps(m, "cold_rate"))
        ax.errorbar(us, cs, xerr=ue, yerr=ce, fmt="o", ms=12, color=METHOD_COLORS[m],
                    capsize=4, label=DISP[m], markeredgecolor="black")
        ax.annotate(DISP[m], (us, cs), textcoords="offset points",
                    xytext=(8, 6), fontsize=8)
    ax.set_xlabel("Resource Utilization (%)  $\\rightarrow$ better")
    ax.set_ylabel("Cold-Start Rate (%)  $\\leftarrow$ better")
    ax.set_title("Utilization vs. Cold-Start Trade-off\n(top-right corner is ideal:"
                 " high utilization, low cold-start)")
    ax.annotate("ideal", (ax.get_xlim()[1] * 0.995, ax.get_ylim()[0]),
                fontsize=9, color="green", ha="right", va="bottom")
    save(fig, "fig22_utilization_coldstart_tradeoff")


def main():
    print("Extra figures...")
    if os.path.exists("data/fusion_sensitivity.npz"):
        fig_fusion_sensitivity()
    if os.path.exists("data/reward_sensitivity.npz"):
        fig_reward_sensitivity()
    if os.path.exists("data/ablation.npz"):
        fig_ablation()
    fig_trace()
    if os.path.exists("data/aggregate_main.npz"):
        fig_tradeoff("main")
    print("Extra figures done.")


if __name__ == "__main__":
    main()
