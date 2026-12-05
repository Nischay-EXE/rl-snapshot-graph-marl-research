"""
Ablation study (Section 4.2.11): sensitivity of the proposed hybrid to the
fusion weights.  Three configurations are compared, all trained for the
ablation horizon of 2000 episodes (per the study protocol):

    Case 1 : w1 = 0.8, w2 = 0.2   (RL-dominant, fixed)
    Case 2 : w1 = 0.2, w2 = 0.8   (Snapshot-dominant, fixed)
    Case 3 : Adaptive  w1 = min(0.9, episode / total_episodes), w2 = 1 - w1

The RL agent is trained once per seed; the three fusion regimes are then
evaluated on the same trained policy (fusion weights act only at decision time).
Convergence traces for the adaptive case are also logged.
"""
import json, time, argparse, os
import numpy as np
from simulator import (Config, WORKLOADS, generate_workload, rollout,
                       QAgent, SnapshotProvisioner)

METRICS = ["latency", "latency_p99", "cold_rate", "throughput",
           "utilization", "f1", "queue"]
CASES = [("w1=0.8, w2=0.2", "fixed", 0.8),
         ("w1=0.2, w2=0.8", "fixed", 0.2),
         ("Adaptive", "adaptive", None)]


def train(cfg, seed, log_every=0):
    rng = np.random.default_rng(2000 + seed)
    agent = QAgent(cfg, rng); snap = SnapshotProvisioner(cfg)
    curve = {"episode": [], **{m: [] for m in METRICS}} if log_every else None
    for ep in range(cfg.total_episodes):
        wl = generate_workload("mixed", cfg.T, rng)
        rollout("RL", cfg, rng, wl, agent=agent, ep=ep, snap=snap, train=True)
        if log_every and (ep % log_every == 0 or ep == cfg.total_episodes - 1):
            acc = {m: [] for m in METRICS}
            for _ in range(4):
                we = generate_workload("mixed", cfg.T, rng)
                r = rollout("Hybrid", cfg, rng, we, agent=agent, ep=ep,
                            snap=snap, train=False)   # adaptive during logging
                for m in METRICS:
                    acc[m].append(r[m])
            curve["episode"].append(ep)
            for m in METRICS:
                curve[m].append(np.mean(acc[m]))
    return agent, snap, curve


def evaluate_case(cfg, agent, snap, seed, mode, w1, n_eval=40):
    rng = np.random.default_rng(7000 + seed)
    cfg.fusion_mode = mode
    ep = cfg.total_episodes
    out = {m: [] for m in METRICS}
    for w in WORKLOADS:
        for _ in range(n_eval):
            wl = generate_workload(w, cfg.T, rng)
            w1o = w1 if mode == "fixed" else None
            r = rollout("Hybrid", cfg, rng, wl, agent=agent, ep=ep,
                        snap=snap, train=False, w1_override=w1o)
            for m in METRICS:
                out[m].append(r[m])
    return {m: float(np.mean(out[m])) for m in METRICS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n_eval", type=int, default=40)
    ap.add_argument("--outdir", default="data")
    args = ap.parse_args()
    t0 = time.time()

    res = {c[0]: {m: [] for m in METRICS} for c in CASES}
    conv_adaptive = []
    for s in range(args.seeds):
        cfg = Config(total_episodes=args.episodes, seed=s)
        agent, snap, curve = train(cfg, s, log_every=200 if s < 8 else 0)
        if curve:
            conv_adaptive.append(curve)
        for label, mode, w1 in CASES:
            r = evaluate_case(cfg, agent, snap, s, mode, w1, n_eval=args.n_eval)
            for m in METRICS:
                res[label][m].append(r[m])
        print(f"  ablation seed {s+1}/{args.seeds} ({time.time()-t0:.1f}s)", flush=True)

    out = {"cases": [c[0] for c in CASES], "metrics": METRICS,
           "res": res, "episodes": args.episodes, "seeds": args.seeds}
    np.savez(os.path.join(args.outdir, "ablation.npz"),
             data=np.array([out], dtype=object))
    if conv_adaptive:
        eps = np.array(conv_adaptive[0]["episode"])
        cc = {"episode": eps}
        for m in METRICS:
            st = np.array([c[m] for c in conv_adaptive])
            cc[f"{m}_mean"] = st.mean(0); cc[f"{m}_std"] = st.std(0)
        np.savez(os.path.join(args.outdir, "ablation_conv.npz"), **cc)
    print(f"DONE ablation: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
