"""
Extra analyses for the rebuttal:
  1. Paired statistical-significance tests (Hybrid vs each baseline) per metric.
  2. Per-decision timing / overhead microbenchmark.
  3. A worked numerical example of one hybrid decision during a burst.
Writes a JSON summary the rebuilt rebuttal can cite.
"""
import json, time
import numpy as np
from scipy import stats
from simulator import (Config, METHODS, WORKLOADS, generate_workload, rollout,
                       QAgent, SnapshotProvisioner, PIDProvisioner, RNNProvisioner,
                       step_metrics, discretize, ACTIONS)

METRICS = [("cold_rate", True), ("latency", True), ("latency_p99", True),
           ("throughput", False), ("utilization", False), ("f1", False),
           ("queue", True)]


def per_seed(agg, m, k):
    return np.mean(np.stack([np.array(agg[m][w][k]) for w in WORKLOADS], 0), 0)


def significance():
    agg = np.load("data/aggregate_main.npz", allow_pickle=True)["agg"][0]
    n = len(agg["RL"]["bursty"]["latency"])
    res = {"n_seeds": n, "tests": {}}
    for k, cost in METRICS:
        hyb = per_seed(agg, "Hybrid", k)
        res["tests"][k] = {}
        for b in ["Snapshot", "PID", "RNN", "RL"]:
            base = per_seed(agg, b, k)
            # paired tests across seeds
            try:
                t_p = stats.ttest_rel(hyb, base).pvalue
            except Exception:
                t_p = float("nan")
            try:
                w_p = stats.wilcoxon(hyb, base).pvalue if np.any(hyb != base) else 1.0
            except Exception:
                w_p = float("nan")
            # Cohen's d (paired)
            diff = hyb - base
            d = diff.mean() / (diff.std(ddof=1) + 1e-9)
            improve = (base.mean() - hyb.mean()) if cost else (hyb.mean() - base.mean())
            res["tests"][k][b] = {
                "hybrid_mean": float(hyb.mean()), "base_mean": float(base.mean()),
                "improvement": float(improve), "t_p": float(t_p),
                "wilcoxon_p": float(w_p), "cohens_d": float(d)}
    return res


def timing():
    cfg = Config(total_episodes=1500, seed=0)
    rng = np.random.default_rng(0)
    agent = QAgent(cfg, rng); snap = SnapshotProvisioner(cfg)
    for ep in range(cfg.total_episodes):     # quick train so timings are realistic
        wl = generate_workload("mixed", cfg.T, rng)
        rollout("RL", cfg, rng, wl, agent=agent, ep=ep, snap=snap, train=True)
    N = 200_000
    # snapshot decide
    snap.reset(); t0 = time.perf_counter()
    for i in range(N):
        snap.decide(6.0 + (i % 20), 1.0)
    t_snap = (time.perf_counter() - t0) / N * 1e6
    # RL greedy decision (state lookup + argmax)
    st = discretize(0, 0, 0, 0.6); t0 = time.perf_counter()
    for i in range(N):
        _ = int(np.argmax(agent.Q[st]))
    t_rl = (time.perf_counter() - t0) / N * 1e6
    # fusion arithmetic
    t0 = time.perf_counter()
    for i in range(N):
        _ = float(np.clip(round(0.9 * 12 + 0.1 * 11), 1, 60))
    t_fuse = (time.perf_counter() - t0) / N * 1e6
    return {"snapshot_us": t_snap, "rl_decision_us": t_rl, "fusion_us": t_fuse,
            "hybrid_total_us": t_snap + t_rl + t_fuse,
            "q_table_entries": int(agent.Q.size)}


def walkthrough():
    """Trace one bursty episode and report a concrete burst step's fusion."""
    cfg = Config(total_episodes=4000, seed=1)
    rng = np.random.default_rng(1)
    agent = QAgent(cfg, rng); snap = SnapshotProvisioner(cfg)
    for ep in range(cfg.total_episodes):
        wl = generate_workload("mixed", cfg.T, rng)
        rollout("RL", cfg, rng, wl, agent=agent, ep=ep, snap=snap, train=True)
    demand = generate_workload("bursty", cfg.T, np.random.default_rng(42))
    # replay and capture the largest step-up (a burst onset)
    C_prev = 6.0; Q_prev = 0.0; snap.reset()
    state = discretize(0, 0, 0, 0.6); d_est = 6.0; d_obs_prev = 6.0; h = 1.15
    ep = cfg.total_episodes; best = None
    for t in range(1, cfg.T):
        D_now = demand[t]; d_obs = demand[t - 1]
        c_snap = snap.decide(d_obs, Q_prev)
        d_est = 0.6 * d_obs + 0.4 * d_est
        d_pred = max(1.0, d_est + 0.8 * (d_obs - d_obs_prev))
        a = int(np.argmax(agent.Q[state]))
        h = float(np.clip(h + ACTIONS[a] * 0.06, 0.92, 1.7))
        c_rl = float(np.clip(round(d_pred * h), 1, cfg.C_max))
        w1 = min(cfg.w1_cap, ep / cfg.total_episodes); w2 = 1 - w1
        c_final = float(np.clip(round(w1 * c_rl + w2 * c_snap), 1, cfg.C_max))
        jump = D_now - demand[t - 1]
        if best is None or jump > best["jump"]:
            best = {"t": t, "jump": float(jump), "D_prev": float(demand[t - 1]),
                    "D_now": float(D_now), "C_prev": float(C_prev),
                    "c_rl": c_rl, "c_snap": c_snap, "w1": round(w1, 3),
                    "w2": round(1 - w1, 3), "c_final": c_final}
        m = step_metrics(C_prev, c_final, D_now, Q_prev, cfg)
        gap = D_now - c_final; qp = m["Q_now"] / (c_final + 1)
        spike = 1 if D_now > 1.3 * demand[t - 1] else 0
        state = discretize(gap, qp, spike, min(c_final, D_now) / (c_final + 1e-9))
        C_prev, Q_prev = c_final, m["Q_now"]; d_obs_prev = d_obs
    return best


def main():
    out = {}
    print("significance..."); out["significance"] = significance()
    print("timing...");       out["timing"] = timing()
    print("walkthrough...");  out["walkthrough"] = walkthrough()
    json.dump(out, open("data/analysis_core.json", "w"), indent=2)

    # human-readable summary
    print("\n=== SIGNIFICANCE (Hybrid vs baselines, n=%d seeds) ===" %
          out["significance"]["n_seeds"])
    for k, _ in METRICS:
        print(f"  {k}:")
        for b, r in out["significance"]["tests"][k].items():
            sig = "***" if r["wilcoxon_p"] < 0.001 else ("**" if r["wilcoxon_p"] < 0.01
                  else ("*" if r["wilcoxon_p"] < 0.05 else "ns"))
            print(f"    vs {b:9s} improve={r['improvement']:+7.2f} "
                  f"p_wilcoxon={r['wilcoxon_p']:.1e} d={r['cohens_d']:+.2f} {sig}")
    t = out["timing"]
    print("\n=== TIMING (per decision) ===")
    print(f"  snapshot={t['snapshot_us']:.3f}us  rl={t['rl_decision_us']:.3f}us  "
          f"fusion={t['fusion_us']:.3f}us  total={t['hybrid_total_us']:.3f}us  "
          f"Qtable={t['q_table_entries']} entries")
    w = out["walkthrough"]
    print("\n=== WALKTHROUGH (burst step) ===")
    print(f"  t={w['t']}: D_prev={w['D_prev']:.1f}->D_now={w['D_now']:.1f} "
          f"(jump +{w['jump']:.1f}) | C_RL={w['c_rl']:.0f}, C_snap={w['c_snap']:.0f}, "
          f"w1={w['w1']}, w2={w['w2']} -> C_final={w['c_final']:.0f}")


if __name__ == "__main__":
    main()
