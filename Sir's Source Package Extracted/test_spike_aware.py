"""
Quick test of a spike-aware runtime fusion override vs the episode-adaptive rule.
During a detected spike the fusion leans on the reactive component AND adds a
safety headroom, so the hybrid provisions extra capacity to absorb the surge.
Compares cold-start / P99 on the bursty workload (agents reused, eval only).
"""
import numpy as np
from simulator import (Config, generate_workload, rollout, QAgent,
                       SnapshotProvisioner, step_metrics, discretize, ACTIONS)

def eval_hybrid(agent, snap, cfg, seeds=8, n_eval=40, mode="adaptive"):
    cold, p99, util = [], [], []
    for s in range(seeds):
        er = np.random.default_rng(7700 + s)
        for _ in range(n_eval):
            demand = generate_workload("bursty", cfg.T, er)
            C_prev = 6.0; Q_prev = 0.0; snap.reset()
            state = discretize(0, 0, 0, 0.6); d_est = 6.0; d_obs_prev = 6.0; h = 1.15
            ep = cfg.total_episodes
            tot_cold = tot_dem = 0.0; lat = []; used = capd = 0.0
            for t in range(cfg.T):
                D_now = demand[t]; d_obs = demand[t-1] if t > 0 else demand[0]
                c_snap = snap.decide(d_obs, Q_prev)
                d_est = 0.6*d_obs + 0.4*d_est
                d_pred = max(1.0, d_est + 0.8*(d_obs - d_obs_prev))
                a = int(np.argmax(agent.Q[state]))
                h = float(np.clip(h + ACTIONS[a]*0.06, 0.92, 1.7))
                c_rl = float(np.clip(round(d_pred*h), cfg.C_min, cfg.C_max))
                w1 = min(cfg.w1_cap, ep/cfg.total_episodes)
                spike_now = 1 if (t > 1 and d_obs > 1.3*demand[t-2]) else 0
                if mode == "spike_aware" and spike_now:
                    # lean reactive + safety headroom during a detected surge
                    base = 0.2*c_rl + 0.8*c_snap
                    c_final = float(np.clip(round(max(base, 1.15*max(c_rl, c_snap))),
                                            cfg.C_min, cfg.C_max))
                else:
                    c_final = float(np.clip(round(w1*c_rl + (1-w1)*c_snap),
                                            cfg.C_min, cfg.C_max))
                m = step_metrics(C_prev, c_final, D_now, Q_prev, cfg)
                tot_cold += m["cold_reqs"]; tot_dem += D_now
                lat.append(m["latency"]); used += min(c_final, D_now); capd += c_final
                gap = D_now - c_final; qp = m["Q_now"]/(c_final+1)
                spk = 1 if (t > 0 and D_now > 1.3*demand[t-1]) else 0
                state = discretize(gap, qp, spk, min(c_final, D_now)/(c_final+1e-9))
                C_prev, Q_prev = c_final, m["Q_now"]; d_obs_prev = d_obs
            cold.append(100*tot_cold/tot_dem); p99.append(np.percentile(lat, 99))
            util.append(100*used/capd)
    return np.mean(cold), np.mean(p99), np.mean(util)

def main():
    cfg = Config(total_episodes=6000, seed=5); rng = np.random.default_rng(1005)
    agent = QAgent(cfg, rng); snap = SnapshotProvisioner(cfg)
    for ep in range(cfg.total_episodes):
        wl = generate_workload("mixed", cfg.T, rng)
        rollout("RL", cfg, rng, wl, agent=agent, ep=ep, snap=snap, train=True)
    for mode in ("adaptive", "spike_aware"):
        c, p, u = eval_hybrid(agent, snap, cfg, mode=mode)
        print(f"  {mode:12s} (bursty): cold={c:5.2f}%  P99={p:6.1f}ms  util={u:5.1f}%")

if __name__ == "__main__":
    main()
