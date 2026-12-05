"""
Sensitivity analysis of the RL reward coefficients (Section 4.2.7).

The multi-objective reward (Eq. 14) is
    R = -(alpha*L + beta*CS + gamma*O + delta*Q) + rho*TP + kappa*RU
Each coefficient is swept over multiplicative factors of its baseline value;
for every setting a fresh RL agent (used by the proposed hybrid) is trained and
evaluated, so the study captures how each objective weight steers the learned
policy's operating point (cold-start, latency, utilisation, F1, composite).
"""
import time, argparse, os
import numpy as np
from simulator import (Config, WORKLOADS, generate_workload, rollout,
                       QAgent, SnapshotProvisioner)

COEFFS = [("alpha", r"$\alpha$ (latency)"),
          ("beta_r", r"$\beta$ (cold-start)"),
          ("gamma", r"$\gamma$ (over-provision)"),
          ("delta_r", r"$\delta$ (queue)"),
          ("rho", r"$\rho$ (throughput)"),
          ("kappa", r"$\kappa$ (utilisation)")]
FACTORS = [0.25, 0.5, 1.0, 2.0, 4.0]
METRICS = ["cold_rate", "latency", "utilization", "f1"]
COST = {"cold_rate", "latency"}


def train_eval(cfg, seed, n_eval):
    rng = np.random.default_rng(4000 + seed)
    agent = QAgent(cfg, rng); snap = SnapshotProvisioner(cfg)
    for ep in range(cfg.total_episodes):
        wl = generate_workload("mixed", cfg.T, rng)
        rollout("RL", cfg, rng, wl, agent=agent, ep=ep, snap=snap, train=True)
    acc = {m: [] for m in METRICS}
    er = np.random.default_rng(8500 + seed)
    for w in WORKLOADS:
        for _ in range(n_eval):
            wl = generate_workload(w, cfg.T, er)
            r = rollout("Hybrid", cfg, er, wl, agent=agent,
                        ep=cfg.total_episodes, snap=snap, train=False)
            for m in METRICS:
                acc[m].append(r[m])
    return {m: float(np.mean(acc[m])) for m in METRICS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2500)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n_eval", type=int, default=20)
    ap.add_argument("--outdir", default="data")
    args = ap.parse_args()
    t0 = time.time()
    base = Config()
    baseline = {c: getattr(base, c) for c, _ in COEFFS}

    # res[coeff][metric] -> array (n_factors, n_seeds)
    res = {c: {m: np.zeros((len(FACTORS), args.seeds)) for m in METRICS}
           for c, _ in COEFFS}
    for c, _ in COEFFS:
        for fi, f in enumerate(FACTORS):
            for s in range(args.seeds):
                cfg = Config(total_episodes=args.episodes, seed=s)
                setattr(cfg, c, baseline[c] * f)
                r = train_eval(cfg, s, args.n_eval)
                for m in METRICS:
                    res[c][m][fi, s] = r[m]
        print(f"  reward-sens {c} done ({time.time()-t0:.1f}s)", flush=True)

    out = {"coeffs": [c for c, _ in COEFFS],
           "coeff_labels": [lab for _, lab in COEFFS],
           "factors": np.array(FACTORS), "metrics": METRICS,
           "baseline": baseline}
    for c, _ in COEFFS:
        for m in METRICS:
            out[f"{c}__{m}_mean"] = res[c][m].mean(1)
            out[f"{c}__{m}_std"] = res[c][m].std(1)
    np.savez(os.path.join(args.outdir, "reward_sensitivity.npz"),
             data=np.array([out], dtype=object))
    print(f"DONE reward-sensitivity: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
