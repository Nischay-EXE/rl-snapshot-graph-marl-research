"""
Sensitivity analysis of the fusion weight (Section 4.2.6).

The proposed hybrid fuses RL and snapshot decisions as
    C_final = w1 * C_RL + w2 * C_snap,   w2 = 1 - w1.
Here w1 is swept on a fixed grid from 0 (pure snapshot) to 1 (pure RL) and the
resulting operating point is evaluated on all workloads.  The adaptive rule
(w1 = min(0.9, e/E)) is marked as a reference.  The RL policy is trained once
per seed and re-evaluated at every w1 (the weight acts only at decision time).
"""
import time, argparse, os
import numpy as np
from simulator import (Config, WORKLOADS, generate_workload, rollout,
                       QAgent, SnapshotProvisioner)

METRICS = ["latency", "cold_rate", "throughput", "utilization", "f1", "latency_p99"]


def train(cfg, seed):
    rng = np.random.default_rng(3000 + seed)
    agent = QAgent(cfg, rng); snap = SnapshotProvisioner(cfg)
    for ep in range(cfg.total_episodes):
        wl = generate_workload("mixed", cfg.T, rng)
        rollout("RL", cfg, rng, wl, agent=agent, ep=ep, snap=snap, train=True)
    return agent, snap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=6000)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--n_eval", type=int, default=30)
    ap.add_argument("--outdir", default="data")
    args = ap.parse_args()
    t0 = time.time()

    w1_grid = np.round(np.linspace(0.0, 1.0, 11), 2)
    # res[metric] -> array (n_w1, n_seeds)
    res = {m: np.zeros((len(w1_grid), args.seeds)) for m in METRICS}
    for s in range(args.seeds):
        cfg = Config(total_episodes=args.episodes, seed=s, fusion_mode="fixed")
        agent, snap = train(cfg, s)
        rng = np.random.default_rng(9000 + s)
        for i, w1 in enumerate(w1_grid):
            acc = {m: [] for m in METRICS}
            for w in WORKLOADS:
                for _ in range(args.n_eval):
                    wl = generate_workload(w, cfg.T, rng)
                    r = rollout("Hybrid", cfg, rng, wl, agent=agent,
                                ep=cfg.total_episodes, snap=snap,
                                train=False, w1_override=float(w1))
                    for m in METRICS:
                        acc[m].append(r[m])
            for m in METRICS:
                res[m][i, s] = np.mean(acc[m])
        print(f"  fusion-sens seed {s+1}/{args.seeds} ({time.time()-t0:.1f}s)",
              flush=True)

    out = {"w1_grid": w1_grid, "metrics": METRICS}
    for m in METRICS:
        out[f"{m}_mean"] = res[m].mean(1)
        out[f"{m}_std"] = res[m].std(1)
    np.savez(os.path.join(args.outdir, "fusion_sensitivity.npz"), **out)
    print(f"DONE fusion-sensitivity: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
