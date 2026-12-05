"""
Driver: trains the RL agent (shared by RL and Hybrid), evaluates all five
methods across bursty/periodic/mixed workloads and many seeds, and saves every
array needed to redraw the paper's figures (now including the Hybrid model).

Outputs (into ./data):
  aggregate.npz     per-(method,workload,seed) evaluation metrics
  convergence.npz   per-episode learning curves (RL and Hybrid) + baselines
  meta.json         run configuration
"""
import json, time, argparse, os
import numpy as np
from simulator import (Config, METHODS, WORKLOADS, generate_workload, rollout,
                       QAgent, PIDProvisioner, RNNProvisioner, SnapshotProvisioner)

METRICS = ["latency", "latency_p50", "latency_p90", "latency_p99",
           "cold_rate", "throughput", "utilization", "f1", "queue"]


def train_agent(cfg, seed, log_every=0, eval_workload="mixed"):
    """Train one Q-agent for cfg.total_episodes; optionally log convergence."""
    rng = np.random.default_rng(1000 + seed)
    agent = QAgent(cfg, rng)
    snap = SnapshotProvisioner(cfg)
    curves = {"episode": [], "rl": {m: [] for m in METRICS},
              "hybrid": {m: [] for m in METRICS}} if log_every else None

    for ep in range(cfg.total_episodes):
        wl = generate_workload(eval_workload, cfg.T, rng)
        rollout("RL", cfg, rng, wl, agent=agent, ep=ep, snap=snap, train=True)
        if log_every and (ep % log_every == 0 or ep == cfg.total_episodes - 1):
            # greedy eval of RL and Hybrid at this checkpoint (avg over few traces)
            rl_acc = {m: [] for m in METRICS}
            hy_acc = {m: [] for m in METRICS}
            for _ in range(4):
                we = generate_workload(eval_workload, cfg.T, rng)
                r_rl = rollout("RL", cfg, rng, we, agent=agent, ep=ep,
                               snap=snap, train=False)
                r_hy = rollout("Hybrid", cfg, rng, we, agent=agent, ep=ep,
                               snap=snap, train=False)
                for m in METRICS:
                    rl_acc[m].append(r_rl[m]); hy_acc[m].append(r_hy[m])
            curves["episode"].append(ep)
            for m in METRICS:
                curves["rl"][m].append(np.mean(rl_acc[m]))
                curves["hybrid"][m].append(np.mean(hy_acc[m]))
    return agent, snap, curves


def evaluate(cfg, agent, snap, seed, n_eval=40):
    """Greedy evaluation of every method on every workload, averaged over
    n_eval freshly-sampled traces.  Returns {method: {workload: {metric: mean}}}."""
    rng = np.random.default_rng(5000 + seed)
    out = {m: {w: {k: [] for k in METRICS} for w in WORKLOADS} for m in METHODS}
    pid = PIDProvisioner(cfg); rnn = RNNProvisioner(cfg, rng)
    ep = cfg.total_episodes  # fully-trained -> adaptive w1 ~ cap
    for w in WORKLOADS:
        for _ in range(n_eval):
            wl = generate_workload(w, cfg.T, rng)
            res = {
                "Snapshot": rollout("Snapshot", cfg, rng, wl, snap=snap),
                "PID":      rollout("PID", cfg, rng, wl, provisioner=pid),
                "RNN":      rollout("RNN", cfg, rng, wl, provisioner=rnn),
                "RL":       rollout("RL", cfg, rng, wl, agent=agent, ep=ep, snap=snap),
                "Hybrid":   rollout("Hybrid", cfg, rng, wl, agent=agent, ep=ep, snap=snap),
            }
            for m in METHODS:
                for k in METRICS:
                    out[m][w][k].append(res[m][k])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10_000)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--n_eval", type=int, default=40)
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--outdir", default="data")
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    t0 = time.time()
    # aggregate[method][workload][metric] -> list over seeds of per-seed means
    agg = {m: {w: {k: [] for k in METRICS} for w in WORKLOADS} for m in METHODS}
    all_curves = []

    for s in range(args.seeds):
        cfg = Config(total_episodes=args.episodes, seed=s)
        # attach controller factories (kept out of Config for pickling simplicity)
        log = args.log_every if s < 8 else 0   # log convergence on first 8 seeds
        agent, snap, curves = train_agent(cfg, s, log_every=log)
        if curves:
            all_curves.append(curves)
        ev = evaluate(cfg, agent, snap, s, n_eval=args.n_eval)
        for m in METHODS:
            for w in WORKLOADS:
                for k in METRICS:
                    agg[m][w][k].append(float(np.mean(ev[m][w][k])))
        print(f"  seed {s+1}/{args.seeds} done  ({time.time()-t0:.1f}s)", flush=True)

    # ---- save aggregate -------------------------------------------------
    np.savez(os.path.join(args.outdir, f"aggregate_{args.tag}.npz"),
             agg=np.array([agg], dtype=object))
    # ---- save convergence ----------------------------------------------
    if all_curves:
        eps = np.array(all_curves[0]["episode"])
        conv = {"episode": eps}
        for lab in ("rl", "hybrid"):
            for m in METRICS:
                stack = np.array([c[lab][m] for c in all_curves])   # seeds x checkpoints
                conv[f"{lab}_{m}_mean"] = stack.mean(0)
                conv[f"{lab}_{m}_std"] = stack.std(0)
        np.savez(os.path.join(args.outdir, f"convergence_{args.tag}.npz"), **conv)

    with open(os.path.join(args.outdir, f"meta_{args.tag}.json"), "w") as f:
        json.dump(vars(args) | {"elapsed_s": time.time() - t0,
                                "metrics": METRICS, "methods": METHODS}, f, indent=2)
    print(f"DONE {args.tag}: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
