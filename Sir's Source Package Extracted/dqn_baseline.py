"""
Deep-RL baseline (DQN) requested by reviewers (PPO/SAC/DQN).

A compact DQN operates on the CONTINUOUS state features (no discretization),
choosing the same headroom-adjustment actions {-1,0,+1} as the tabular agent.
This provides (a) a modern deep-RL baseline and (b) direct evidence on whether
the tabular discretization loses anything versus a continuous-state network.

Outputs data/dqn_compare.npz : per-(method, workload, seed) metrics for
Snapshot, PID, RNN, DQN, RL(tabular), and the proposed Hybrid, evaluated on the
SAME traces for a fair head-to-head.
"""
import time, argparse, os, random
import numpy as np
import torch
import torch.nn as nn
from collections import deque
from simulator import (Config, WORKLOADS, generate_workload, rollout, step_metrics,
                       discretize, QAgent, SnapshotProvisioner, PIDProvisioner,
                       RNNProvisioner, ACTIONS)

torch.set_num_threads(2)
METRICS = ["latency", "latency_p99", "cold_rate", "throughput", "utilization",
           "f1", "queue"]
H_LO, H_HI, H_STEP = 0.92, 1.7, 0.06


class QNet(nn.Module):
    def __init__(self, n_in=5, n_out=3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(),
                                 nn.Linear(64, n_out))

    def forward(self, x):
        return self.net(x)


def feat(gap, qp, spike, ru, h):
    """Continuous DQN state (normalised)."""
    return np.array([np.tanh(gap / 8.0), min(qp, 4.0) / 4.0, float(spike),
                     ru, (h - H_LO) / (H_HI - H_LO)], dtype=np.float32)


def dqn_episode(net, tgt, opt, buf, cfg, rng, demand, eps, train, gen):
    T = len(demand); C_prev = 6.0; Q_prev = 0.0
    snap = gen["snap"]; snap.reset()
    d_est = 6.0; d_obs_prev = 6.0; h = 1.15
    s = feat(0, 0, 0, 0.6, h)
    tot = {k: 0.0 for k in ("lat", "cold", "over", "under", "served", "dem",
                            "drop", "cap", "used", "q")}
    lat_series = []; f1_tp = f1_fp = f1_fn = 0.0
    for t in range(T):
        D_now = demand[t]; d_obs = demand[t - 1] if t > 0 else demand[0]
        d_est = 0.6 * d_obs + 0.4 * d_est
        d_pred = max(1.0, d_est + 0.8 * (d_obs - d_obs_prev))
        # epsilon-greedy over the network
        if train and random.random() < eps:
            a = random.randint(0, 2)
        else:
            with torch.no_grad():
                a = int(net(torch.from_numpy(s)).argmax().item())
        h = float(np.clip(h + ACTIONS[a] * H_STEP, H_LO, H_HI))
        C_now = float(np.clip(round(d_pred * h), cfg.C_min, cfg.C_max))
        m = step_metrics(C_prev, C_now, D_now, Q_prev, cfg)
        util_inst = min(C_now, D_now) / (C_now + 1e-9)
        r = (-(cfg.alpha * (m["latency"] - cfg.base_latency) + cfg.beta_r * m["cold_reqs"]
               + cfg.gamma * m["over"] + cfg.delta_r * (m["Q_now"] + m["dropped"]))
             + cfg.rho * m["served"] + cfg.kappa * util_inst * 10)
        gap = D_now - C_now; qp = m["Q_now"] / (C_now + 1)
        spike = 1 if (t > 0 and D_now > 1.3 * demand[t - 1]) else 0
        s2 = feat(gap, qp, spike, util_inst, h)
        if train:
            buf.append((s, a, r / 50.0, s2))
            if len(buf) >= 256 and (t % 2 == 0):     # update every 2 steps (2x faster)
                batch = random.sample(buf, 128)
                bs = torch.from_numpy(np.stack([b[0] for b in batch]))
                ba = torch.tensor([b[1] for b in batch])
                br = torch.tensor([b[2] for b in batch], dtype=torch.float32)
                bs2 = torch.from_numpy(np.stack([b[3] for b in batch]))
                q = net(bs).gather(1, ba.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    tq = br + cfg.lam * tgt(bs2).max(1).values
                loss = nn.functional.smooth_l1_loss(q, tq)
                opt.zero_grad(); loss.backward(); opt.step()
        # accumulate metrics
        tot["lat"] += m["latency"]; lat_series.append(m["latency"])
        tot["cold"] += m["cold_reqs"]; tot["over"] += m["over"]
        tot["served"] += m["served"]; tot["dem"] += D_now; tot["drop"] += m["dropped"]
        tot["cap"] += C_now; tot["used"] += min(C_now, D_now); tot["q"] += m["Q_now"]
        f1_tp += min(C_now, D_now); f1_fp += m["over"]; f1_fn += m["under"]
        s = s2; C_prev, Q_prev = C_now, m["Q_now"]; d_obs_prev = d_obs
    la = np.array(lat_series)
    prec = f1_tp / max(1e-9, f1_tp + f1_fp); rec = f1_tp / max(1e-9, f1_tp + f1_fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return dict(latency=tot["lat"] / T, latency_p99=float(np.percentile(la, 99)),
                cold_rate=100 * tot["cold"] / max(1e-9, tot["dem"]),
                throughput=100 * (tot["dem"] - tot["drop"]) / max(1e-9, tot["dem"]),
                utilization=100 * tot["used"] / max(1e-9, tot["cap"]),
                f1=100 * f1, queue=tot["q"] / T)


def train_dqn(cfg, seed, episodes):
    random.seed(seed); torch.manual_seed(seed)
    net = QNet(); tgt = QNet(); tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    buf = deque(maxlen=20000); rng = np.random.default_rng(6000 + seed)
    gen = {"snap": SnapshotProvisioner(cfg)}
    for ep in range(episodes):
        eps = max(0.05, 0.9 * (1 - ep / (0.7 * episodes)))
        wl = generate_workload("mixed", cfg.T, rng)
        dqn_episode(net, tgt, opt, buf, cfg, rng, wl, eps, True, gen)
        if ep % 20 == 0:
            tgt.load_state_dict(net.state_dict())
    return net, gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--dqn_episodes", type=int, default=2500)
    ap.add_argument("--tab_episodes", type=int, default=10000)
    ap.add_argument("--n_eval", type=int, default=30)
    args = ap.parse_args()
    t0 = time.time()
    methods = ["Snapshot", "PID", "RNN", "DQN", "RL", "Hybrid"]
    agg = {m: {w: {k: [] for k in METRICS} for w in WORKLOADS} for m in methods}

    for s in range(args.seeds):
        cfg = Config(total_episodes=args.tab_episodes, seed=s)
        # tabular agent (for RL + Hybrid)
        rng = np.random.default_rng(1000 + s)
        agent = QAgent(cfg, rng); snap = SnapshotProvisioner(cfg)
        for ep in range(args.tab_episodes):
            wl = generate_workload("mixed", cfg.T, rng)
            rollout("RL", cfg, rng, wl, agent=agent, ep=ep, snap=snap, train=True)
        # DQN agent
        net, gen = train_dqn(cfg, s, args.dqn_episodes)
        # fair evaluation on identical traces
        er = np.random.default_rng(5000 + s)
        pid = PIDProvisioner(cfg); rnn = RNNProvisioner(cfg, er)
        for w in WORKLOADS:
            for _ in range(args.n_eval):
                wl = generate_workload(w, cfg.T, er)
                res = {
                    "Snapshot": rollout("Snapshot", cfg, er, wl, snap=snap),
                    "PID": rollout("PID", cfg, er, wl, provisioner=pid),
                    "RNN": rollout("RNN", cfg, er, wl, provisioner=rnn),
                    "RL": rollout("RL", cfg, er, wl, agent=agent,
                                  ep=args.tab_episodes, snap=snap),
                    "Hybrid": rollout("Hybrid", cfg, er, wl, agent=agent,
                                      ep=args.tab_episodes, snap=snap),
                    "DQN": dqn_episode(net, None, None, None, cfg, er, wl, 0.0,
                                       False, gen),
                }
                for m in methods:
                    for k in METRICS:
                        agg[m][w][k].append(res[m][k])
        print(f"  dqn-compare seed {s+1}/{args.seeds} ({time.time()-t0:.1f}s)",
              flush=True)
    np.savez("data/dqn_compare.npz", agg=np.array([agg], dtype=object))
    # summary
    print("\n=== DQN vs others (mean over seeds/workloads) ===")
    for k in METRICS:
        row = f"{k:12s}"
        for m in methods:
            v = np.mean([np.mean(agg[m][w][k]) for w in WORKLOADS])
            row += f" {m[:4]}={v:6.1f}"
        print(row)
    print(f"DONE dqn-compare: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
