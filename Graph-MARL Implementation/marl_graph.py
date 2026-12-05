"""Graph-attention multi-agent extension; the RL-Snapshot baseline is untouched.

Requires PyTorch. Run from this directory so the original simulator can be imported.
Each graph node is one service agent. A shared GAT produces a three-action Q vector
per node; all agents learn from the same summed team reward (centralized training,
decentralized per-node action selection).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from simulator import Config, ACTIONS, step_metrics


class GraphAttentionLayer(nn.Module):
    """Separate incoming/outgoing GAT messages for directed service edges."""
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_proj = nn.Linear(in_features, out_features, bias=False)
        self.out_proj = nn.Linear(in_features, out_features, bias=False)
        self.in_src = nn.Parameter(torch.empty(out_features))
        self.in_dst = nn.Parameter(torch.empty(out_features))
        self.out_src = nn.Parameter(torch.empty(out_features))
        self.out_dst = nn.Parameter(torch.empty(out_features))
        for layer in (self.in_proj, self.out_proj):
            nn.init.xavier_uniform_(layer.weight)
        for parameter in (self.in_src, self.in_dst, self.out_src, self.out_dst):
            nn.init.normal_(parameter, std=0.1)

    def forward(self, x, adjacency):
        eye = torch.eye(x.shape[0], dtype=torch.bool, device=x.device)

        def aggregate(projection, source_attention, target_attention, neighbors):
            h = projection(x)
            logits = F.leaky_relu((h @ source_attention)[:, None]
                                  + (h @ target_attention)[None, :], 0.2)
            mask = neighbors.bool() | eye
            weights = torch.softmax(
                logits.masked_fill(~mask, torch.finfo(logits.dtype).min), dim=1)
            return weights @ h

        # adjacency[u, v] means u calls v. The downstream node receives the
        # upstream message; the upstream node also observes downstream state.
        incoming = aggregate(self.in_proj, self.in_src, self.in_dst, adjacency.T)
        outgoing = aggregate(self.out_proj, self.out_src, self.out_dst, adjacency)
        return F.elu(incoming + outgoing)


class GraphQNetwork(nn.Module):
    def __init__(self, n_features=5, hidden=48, n_actions=3):
        super().__init__()
        self.gat1 = GraphAttentionLayer(n_features, hidden)
        self.gat2 = GraphAttentionLayer(hidden, hidden)
        self.head = nn.Linear(hidden, n_actions)

    def forward(self, x, adjacency):
        h = self.gat1(x, adjacency)
        h = self.gat2(h, adjacency)
        return self.head(h)


def normalize_adjacency(n_nodes, edges):
    """Directed binary adjacency. Edges are explicit (upstream, downstream)."""
    a = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for u, v in edges:
        if u < 0 or v < 0 or u >= n_nodes or v >= n_nodes or u == v:
            raise ValueError(f"invalid service edge {(u, v)}")
        a[u, v] = 1.0
    return torch.as_tensor(a)


def node_features(demand, queue, capacity, utilization, headroom, previous_demand):
    gap = demand - capacity
    pressure = queue / (capacity + 1.0)
    spike = (demand > 1.3 * np.maximum(previous_demand, 1e-9)).astype(np.float32)
    return np.column_stack((np.tanh(gap / 8.0), np.minimum(pressure, 4.0) / 4.0,
                            spike,
                            utilization, (headroom - 0.92) / (1.70 - 0.92))).astype(np.float32)


def project_capacity(proposals, weights, cfg):
    """Round per-service proposals while enforcing the baseline aggregate bounds."""
    n = len(proposals)
    lo, hi = int(cfg.C_min), int(cfg.C_max)
    if n > hi:
        raise ValueError("number of services cannot exceed aggregate C_max")
    p = np.maximum(0.0, proposals.astype(float))
    if p.sum() > hi:
        p *= hi / p.sum()
    out = np.floor(p).astype(int)
    remainder = min(hi - int(out.sum()), max(0, int(round(p.sum())) - int(out.sum())))
    if remainder:
        order = np.argsort(-(p - out))
        out[order[:remainder]] += 1
    deficit = max(0, lo - int(out.sum()))
    if deficit:
        order = np.argsort(-weights)
        for i in range(deficit):
            out[order[i % n]] += 1
    return out.astype(float)


def rollout_marl(cfg, demand_total, weights, adjacency, online, target=None,
                 optimizer=None, epsilon=0.0, train=False, rng=None):
    """One cooperative episode for a fixed aggregate trace split across services."""
    rng = np.random.default_rng() if rng is None else rng
    demand_array = np.asarray(demand_total, dtype=float)
    if demand_array.ndim == 1:
        n, T = len(weights), len(demand_array)
        parts = demand_array[:, None] * weights[None, :]
    elif demand_array.ndim == 2:
        T, n = demand_array.shape
        if n != len(weights):
            raise ValueError("per-service trace columns must match graph node count")
        parts = demand_array
    else:
        raise ValueError("demand must be a 1D aggregate trace or 2D service-by-time matrix")
    device = next(online.parameters()).device
    adj = adjacency.to(device)
    caps = np.zeros(n, dtype=float); caps[0] = float(cfg.C_min)
    queues = np.zeros(n, dtype=float)
    h = np.full(n, 1.15, dtype=float)
    d_est = np.maximum(1.0, parts[0].copy())
    obs_prev = d_est.copy()
    util = np.ones(n, dtype=float) * 0.6
    metrics = {k: 0.0 for k in ("latency", "cold", "cold_events", "over", "served", "demand", "drop", "cap", "used", "queue", "under")}
    latencies = []
    for t in range(T):
        observed = parts[max(0, t - 1)]
        d_est = 0.6 * observed + 0.4 * d_est
        pred = np.maximum(1.0, d_est + 0.8 * (observed - obs_prev))
        x = node_features(observed, queues, caps, util, h, obs_prev)
        xt = torch.as_tensor(x, device=device)
        qs = online(xt, adj)
        # Transfer the greedy action vector once per step. Pulling one .item()
        # per agent would synchronize the GPU repeatedly for larger graphs.
        actions = qs.argmax(dim=1).detach().cpu().numpy().astype(int, copy=False)
        if train and epsilon > 0:
            explore = rng.random(n) < epsilon
            actions[explore] = rng.integers(0, 3, size=int(explore.sum()))
        h = np.clip(h + ACTIONS[actions] * 0.06, 0.92, 1.70)
        proposals = np.clip(np.rint(pred * h), 0, cfg.C_max)
        new_caps = project_capacity(proposals, weights, cfg)
        local = []
        reward = 0.0
        for i in range(n):
            m = step_metrics(caps[i], new_caps[i], parts[t, i], queues[i], cfg)
            ui = min(new_caps[i], parts[t, i]) / (new_caps[i] + 1e-9)
            ri = (-(cfg.alpha * (m["latency"] - cfg.base_latency) + cfg.beta_r * m["cold_reqs"]
                    + cfg.gamma * m["over"] + cfg.delta_r * (m["Q_now"] + m["dropped"]))
                  + cfg.rho * m["served"] + cfg.kappa * ui * 10.0)
            reward += ri
            local.append((m, ui))
        # Reward and transitions are scaled consistently to avoid large-team targets.
        team_reward = reward / n / 50.0
        next_q = np.zeros(n, dtype=float)
        next_x_rows = []
        for i, (m, ui) in enumerate(local):
            queues[i] = m["Q_now"]
            caps[i] = new_caps[i]
            util[i] = ui
            metrics["latency"] += m["latency"] / n
            metrics["cold"] += m["cold_reqs"]
            metrics["cold_events"] += m["cold_event"]
            metrics["over"] += m["over"]
            metrics["under"] += m["under"]
            metrics["served"] += m["served"]
            metrics["demand"] += parts[t, i]
            metrics["drop"] += m["dropped"]
            metrics["cap"] += new_caps[i]
            metrics["used"] += min(new_caps[i], parts[t, i])
            metrics["queue"] += m["Q_now"] / n
            latencies.append(m["latency"])
        obs_next = parts[t]
        next_x = node_features(obs_next, queues, caps, util, h, observed)
        if train:
            nxt = torch.as_tensor(next_x, device=device)
            with torch.no_grad():
                bootstrap = target(nxt, adj).max(1).values
                y = torch.full((n,), team_reward, device=device) + cfg.lam * bootstrap
            selected = qs.gather(1, torch.as_tensor(actions, device=device).view(-1, 1)).squeeze(1)
            loss = F.smooth_l1_loss(selected, y)
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(online.parameters(), 5.0)
            optimizer.step()
        obs_prev = parts[t].copy()
    raw_demand = float(metrics["demand"])
    demand = max(raw_demand, 1e-9)
    cap_total = max(metrics["cap"], 1e-9)
    prec = metrics["used"] / max(metrics["used"] + metrics["over"], 1e-9)
    rec = metrics["used"] / max(metrics["used"] + metrics["under"], 1e-9)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return dict(latency=metrics["latency"] / T,
                latency_p50=float(np.percentile(latencies, 50)),
                latency_p90=float(np.percentile(latencies, 90)),
                latency_p99=float(np.percentile(latencies, 99)),
                cold_rate=100 * metrics["cold"] / demand,
                cold_rate_steps=100 * metrics["cold_events"] / (T * n),
                # A no-request interval has undefined goodput. Use zero here,
                # matching the baseline simulator's convention, rather than
                # reporting 100% because the denominator was epsilon-clamped.
                throughput=(100 * (raw_demand - metrics["drop"]) / demand
                            if raw_demand > 1e-9 else 0.0),
                utilization=100 * metrics["used"] / cap_total,
                f1=100 * f1, queue=metrics["queue"] / T)


class GraphMARL:
    def __init__(self, n_nodes, edges, seed=0, lr=1e-3, device="auto"):
        torch.manual_seed(seed)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but this PyTorch environment cannot access a CUDA GPU")
        self.device = torch.device(device)
        self.adjacency = normalize_adjacency(n_nodes, edges)
        self.online = GraphQNetwork().to(self.device)
        self.target = GraphQNetwork().to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)

    def train_episode(self, cfg, demand, weights, epsilon, rng):
        out = rollout_marl(cfg, demand, weights, self.adjacency, self.online,
                           self.target, self.optimizer, epsilon, True, rng)
        return out

    def evaluate(self, cfg, demand, weights, rng):
        return rollout_marl(cfg, demand, weights, self.adjacency, self.online,
                            epsilon=0.0, train=False, rng=rng)

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())
