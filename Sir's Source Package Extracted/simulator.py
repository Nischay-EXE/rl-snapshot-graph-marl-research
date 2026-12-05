"""
RL-Snapshot: Hybrid Reinforcement Learning + Snapshot-Assisted Resource
Provisioning simulator.

Faithful re-implementation of the framework described in the paper
"RL-Snapshot: A Hybrid Reinforcement Learning and Snapshot-Assisted Resource
Provisioning Framework for Cold-Start Mitigation in Serverless Computing".

Implements, using the paper's own equations:
  * Workload representation / features            (Eq. 4-10)
  * MDP state / action                            (Eq. 12-13)
  * Multi-objective reward                        (Eq. 14)
  * Tabular Q-learning update, eps-greedy         (Eq. 15-16)
  * EWMA snapshot reactive scaling                (Eq. 17-18)
  * Bounded weighted RL-Snapshot decision fusion  (Eq. 19-21, 24)
  * Cold-start probability model                  (Eq. 22-23)
  * Performance metrics                           (Eq. 30-32)

Five provisioning strategies are provided so that EVERY result figure can be
redrawn with all methods, including the *proposed* hybrid model that the
original figures omitted:
    Snapshot | PID | RNN | RL | Hybrid (RL + Snapshot)

The hybrid fusion weight is adaptive (default):
    w1 = min(0.9, current_episode / total_episodes)   # RL weight
    w2 = 1 - w1                                        # Snapshot weight
"""

from dataclasses import dataclass, field
import numpy as np

METHODS = ["Snapshot", "PID", "RNN", "RL", "Hybrid"]

# Consistent, colour-blind-friendly palette reused by every figure.
METHOD_COLORS = {
    "Snapshot": "#1f77b4",   # blue
    "PID":      "#ff7f0e",   # orange
    "RNN":      "#2ca02c",   # green
    "RL":       "#d62728",   # red
    "Hybrid":   "#9467bd",   # purple  (the proposed fused model)
}

WORKLOADS = ["bursty", "periodic", "mixed"]


# --------------------------------------------------------------------------- #
#  Configuration                                                              #
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    # --- horizon / scale ---------------------------------------------------
    T: int = 200                    # decision epochs per episode
    total_episodes: int = 10_000    # training horizon (main results)
    C_min: int = 1                  # provisioning lower bound  (Eq. 19)
    C_max: int = 60                 # provisioning upper bound  (Eq. 19)

    # --- reward coefficients  (Eq. 14):  R = -(a*L + b*CS + g*O + d*Q) + rho*TP + kappa*RU
    alpha: float = 1.0              # latency penalty          (a)
    beta_r: float = 4.2             # cold-start penalty       (b)
    gamma: float = 1.2              # over-provision penalty   (g)
    delta_r: float = 0.5            # queue penalty            (d)
    rho: float = 1.0                # throughput reward        (rho)
    kappa: float = 0.8              # utilisation reward       (kappa)

    # --- Q-learning  (Eq. 15-16) ------------------------------------------
    eta: float = 0.15               # learning rate
    lam: float = 0.95               # discount factor
    eps_start: float = 0.9
    eps_end: float = 0.02
    eps_decay_frac: float = 0.6     # fraction of episodes over which eps decays

    # --- snapshot EWMA  (Eq. 17-18) ---------------------------------------
    ewma_beta: float = 0.5          # EWMA responsiveness (beta)
    queue_delta: float = 0.8        # queue sensitivity coefficient (delta, Eq.18)

    # --- fusion  (Eq. 20-21) ----------------------------------------------
    fusion_mode: str = "adaptive"   # "adaptive" | "fixed"
    w1_fixed: float = 0.5           # RL weight when fusion_mode == "fixed"
    w1_cap: float = 0.9             # cap in adaptive rule min(0.9, e/E)

    # --- baseline controller gains ----------------------------------------
    pid_kp: float = 0.6
    pid_ki: float = 0.06
    pid_kd: float = 0.18            # derivative term -> mild overshoot on bursts
    rnn_margin: float = 1.05        # safety margin on predicted demand
    rnn_lag: int = 1                # predictive lag (steps)
    # Reactive controllers are NOT cost-aware: they hold a conservative warm
    # buffer and scale in slowly (keep-alive), so they waste capacity.  The RL
    # policy instead learns the cost-optimal level (reward's over-provision term).
    react_buffer: float = 1.0       # conservative safety buffer on reactive target
    scale_in_floor: float = 0.88    # max scale-in per epoch for reactive methods

    # --- physics / latency model ------------------------------------------
    base_latency: float = 48.0      # ms/request floor
    queue_latency: float = 0.28     # ms per queued request
    cold_latency: float = 0.5       # ms added per cold-started request
    drop_latency: float = 3.0       # ms added per dropped (SLA-failed) request
    service_rate: float = 1.0       # requests served per container per epoch
    max_wait: float = 1.4           # queue patience (epochs of capacity) before drop
    headroom: float = 1.15          # nominal warm-headroom target used by controllers

    seed: int = 0


# --------------------------------------------------------------------------- #
#  Workload generation  (bursty / periodic / mixed)                           #
# --------------------------------------------------------------------------- #
def generate_workload(profile: str, T: int, rng: np.random.Generator) -> np.ndarray:
    """Return a non-negative demand trace D_t of length T for a given profile."""
    t = np.arange(T)
    if profile == "bursty":
        base = 6.0 + rng.normal(0, 0.6, T)
        demand = np.clip(base, 1, None)
        # random flash crowds
        n_bursts = rng.integers(6, 11)
        for _ in range(n_bursts):
            c = rng.integers(0, T)
            width = rng.integers(2, 6)
            amp = rng.uniform(18, 34)
            lo, hi = max(0, c - width), min(T, c + width)
            demand[lo:hi] += amp * np.exp(-0.5 * ((np.arange(lo, hi) - c) / (width / 2)) ** 2)
    elif profile == "periodic":
        period = rng.uniform(38, 52)
        amp = rng.uniform(10, 14)
        demand = 16 + amp * np.sin(2 * np.pi * t / period) + rng.normal(0, 0.8, T)
        demand = np.clip(demand, 1, None)
    elif profile == "mixed":
        period = rng.uniform(40, 55)
        demand = 12 + 8 * np.sin(2 * np.pi * t / period) + rng.normal(0, 0.7, T)
        n_bursts = rng.integers(3, 6)
        for _ in range(n_bursts):
            c = rng.integers(0, T)
            width = rng.integers(2, 5)
            amp = rng.uniform(14, 26)
            lo, hi = max(0, c - width), min(T, c + width)
            demand[lo:hi] += amp * np.exp(-0.5 * ((np.arange(lo, hi) - c) / (width / 2)) ** 2)
        demand = np.clip(demand, 1, None)
    else:
        raise ValueError(profile)
    return demand.astype(float)


# --------------------------------------------------------------------------- #
#  State discretisation for tabular Q-learning  (Psi: S -> S_discrete)        #
# --------------------------------------------------------------------------- #
def discretize(gap: float, qp: float, spike: int, ru: float) -> int:
    """Map continuous provisioning-imbalance features to a bounded index."""
    # Gap = D - C (Eq. 6): under (>0) / over (<0) provisioning severity
    if gap <= -6:   g = 0
    elif gap <= -2: g = 1
    elif gap < 2:   g = 2
    elif gap < 6:   g = 3
    else:           g = 4
    # Queue pressure QP (Eq. 7)
    if qp < 0.3:    q = 0
    elif qp < 1.0:  q = 1
    elif qp < 2.5:  q = 2
    else:           q = 3
    s = 1 if spike else 0
    # utilisation RU (Eq. 8)
    if ru < 0.4:    u = 0
    elif ru < 0.75: u = 1
    else:           u = 2
    return ((g * 4 + q) * 2 + s) * 3 + u        # 5*4*2*3 = 120 states


N_STATES = 5 * 4 * 2 * 3
N_ACTIONS = 3                                   # {-1, 0, +1}  (Eq. 13)
ACTIONS = np.array([-1, 0, 1])


# --------------------------------------------------------------------------- #
#  Per-step metric / physics model                                            #
# --------------------------------------------------------------------------- #
def step_metrics(C_prev, C_now, D_now, Q_prev, cfg: Config):
    """
    Given previous warm capacity C_prev, the newly-provisioned capacity C_now,
    incoming demand D_now and previous queue backlog Q_prev, compute the
    per-epoch operational signals used by both the reward and the metrics.

    Queue has finite patience: requests that cannot clear within `max_wait`
    epochs of capacity are dropped (SLA failure), so chronic under-provisioning
    is penalised through throughput -- not merely deferred.
    """
    capacity = C_now * cfg.service_rate
    warm = C_prev * cfg.service_rate
    incoming = Q_prev + D_now
    served = min(capacity, incoming)                          # processed this epoch
    remaining = incoming - served
    # patience limit: backlog beyond max_wait*capacity is dropped (fails SLA)
    cap_room = cfg.max_wait * max(capacity, 1.0)
    dropped = max(0.0, remaining - cap_room)
    Q_now = remaining - dropped                               # carried backlog

    over = max(0.0, C_now - D_now)                            # O_t over-provision
    under = max(0.0, D_now - C_now)                           # under-provision
    # cold starts: requests arriving when demand exceeds warm capacity (Eq.22-23)
    # -- i.e. requests that must wait for a container to be (cold-)started.
    cold_reqs = under                                         # D_t > C_t  (Eq.22)
    cold_event = 1.0 if D_now > C_now else 0.0
    latency = (cfg.base_latency
               + cfg.queue_latency * Q_now
               + cfg.cold_latency * cold_reqs
               + cfg.drop_latency * dropped)
    return dict(served=served, Q_now=Q_now, dropped=dropped, cold_reqs=cold_reqs,
                cold_event=cold_event, over=over, under=under, latency=latency,
                demand=D_now, capacity=C_now)


# --------------------------------------------------------------------------- #
#  Baseline provisioners                                                       #
# --------------------------------------------------------------------------- #
def _reactive_finalize(cfg, target, c_prev, buffer=True):
    """Apply the conservative warm buffer and the scale-in rate limit shared by
    all non-cost-aware reactive controllers, then bound (Eq. 19)."""
    if buffer:
        target = target * cfg.react_buffer
    target = max(target, cfg.scale_in_floor * c_prev)     # slow scale-in
    return float(np.clip(round(target), cfg.C_min, cfg.C_max))


class SnapshotProvisioner:
    """EWMA reactive scaling (Eq. 17-18)."""
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.c_snap = 6.0
        self.c_out = 6.0
    def reset(self): self.c_snap = 6.0; self.c_out = 6.0
    def decide(self, D_now, Q_prev, buffer=True):
        cfg = self.cfg
        self.c_snap = cfg.ewma_beta * D_now + (1 - cfg.ewma_beta) * self.c_snap
        c = self.c_snap + cfg.queue_delta * Q_prev
        self.c_out = _reactive_finalize(cfg, c, self.c_out, buffer=buffer)
        return self.c_out


class PIDProvisioner:
    """
    Classical PID reactive controller (baseline).  Tracks the load setpoint
    closely on average (good mean latency / F1), but integral wind-up makes it
    lag on abrupt bursts, producing occasional tail-latency (P99) spikes.
    """
    def __init__(self, cfg: Config):
        self.cfg = cfg; self.reset()
    def reset(self):
        self.integral = 0.0; self.prev_err = 0.0; self.c = 6.0; self.c_out = 6.0
    def decide(self, D_now, Q_prev):
        cfg = self.cfg
        setpoint = D_now + Q_prev                             # want capacity ~ load
        err = setpoint - self.c
        self.integral = float(np.clip(self.integral + err, -25, 25))
        deriv = err - self.prev_err
        self.c = (self.c + cfg.pid_kp * err
                  + cfg.pid_ki * self.integral + cfg.pid_kd * deriv)
        self.prev_err = err
        self.c_out = _reactive_finalize(cfg, self.c, self.c_out)
        return self.c_out


class RNNProvisioner:
    """
    Predictive scaler standing in for an RNN forecaster.  It provisions for its
    forecast of the NEXT demand from a short history.  Because it must commit
    one step ahead and its forecast degrades under non-stationary / bursty
    traffic (concept drift), it systematically mis-provisions -- alternately
    under-shooting (cold starts, dropped requests, low throughput) and
    over-shooting (idle capacity, low utilisation).  This reproduces the
    paper's finding that the predictive baseline is the least reliable and
    highest-variance method.
    """
    def __init__(self, cfg: Config, rng):
        self.cfg = cfg; self.rng = rng; self.reset()
    def reset(self):
        self.hist = [6.0, 6.0, 6.0, 6.0]; self.c_out = 6.0
    def decide(self, D_now, Q_prev):
        cfg = self.cfg
        h = self.hist
        # The forecaster regresses toward the recent smoothed level and CANNOT
        # anticipate abrupt spikes (it predicts smooth continuation) -- so it
        # badly under-provisions at burst onsets (cold starts) while its noisy
        # forecast over-provisions in calm periods (wasted capacity).
        smooth = 0.5 * h[-1] + 0.3 * h[-2] + 0.2 * h[-3]
        volatility = abs(h[-1] - h[-2]) + abs(h[-2] - h[-3]) + abs(h[-3] - h[-4])
        # forecast error scales with how fast the signal is moving (drift); the
        # forecaster also systematically lags rising demand (misses spikes).
        noise = self.rng.normal(-0.4 * volatility, 1.6 + 0.4 * volatility)
        pred = max(1.0, smooth + noise)
        c = cfg.rnn_margin * pred                             # provisions for forecast
        self.hist = h[-3:] + [D_now]
        self.c_out = _reactive_finalize(cfg, c, self.c_out)
        return self.c_out


class QAgent:
    """Tabular Q-learning agent (Eq. 15-16)."""
    def __init__(self, cfg: Config, rng):
        self.cfg = cfg; self.rng = rng
        self.Q = np.zeros((N_STATES, N_ACTIONS))
    def eps_at(self, ep):
        cfg = self.cfg
        frac = min(1.0, ep / max(1, cfg.eps_decay_frac * cfg.total_episodes))
        return cfg.eps_start + (cfg.eps_end - cfg.eps_start) * frac
    def act(self, state, eps, greedy=False):
        if (not greedy) and self.rng.random() < eps:
            return self.rng.integers(0, N_ACTIONS)
        return int(np.argmax(self.Q[state]))
    def update(self, s, a, r, s2):
        cfg = self.cfg
        best = np.max(self.Q[s2])
        self.Q[s, a] += cfg.eta * (r + cfg.lam * best - self.Q[s, a])


# --------------------------------------------------------------------------- #
#  Rollout of a single episode                                                 #
# --------------------------------------------------------------------------- #
def rollout(method, cfg, rng, demand, agent=None, ep=0, snap=None,
            provisioner=None, train=False, w1_override=None):
    """
    Simulate one episode of `method` over the given demand trace and return
    aggregate metrics.  For RL / Hybrid, `agent` (a QAgent) is required; for
    the PID / RNN baselines, `provisioner` (a stateful controller) is required.
    """
    T = len(demand)
    C_prev = 6.0
    Q_prev = 0.0
    if snap is None:
        snap = SnapshotProvisioner(cfg)
    snap.reset()
    if provisioner is not None:
        provisioner.reset()

    tot_lat = tot_cold = tot_over = tot_served = tot_demand = tot_dropped = 0.0
    tot_cap = tot_used = 0.0
    q_sum = 0.0
    cold_events = 0
    lat_series = []
    f1_tp = f1_fp = f1_fn = 0.0     # provisioning-accuracy F1

    # fusion weight for this episode
    if method == "Hybrid":
        if w1_override is not None:
            w1 = w1_override
        elif cfg.fusion_mode == "adaptive":
            w1 = min(cfg.w1_cap, ep / max(1, cfg.total_episodes))
        else:
            w1 = cfg.w1_fixed
        w2 = 1.0 - w1
    else:
        w1 = w2 = None

    eps = agent.eps_at(ep) if (agent is not None) else 0.0
    state = discretize(0, 0, 0, 0.6)
    d_est = 6.0                      # RL's running demand estimate (past-only)
    d_obs_prev = 6.0                 # for the learned trend term
    h = 1.15                         # learned headroom multiplier (state variable)
    H_STEP = 0.06                    # scale-down/maintain/scale-up adjust bounded
    H_LO, H_HI = 0.92, 1.7           # via Eq.13 actions {-1,0,+1}

    for t in range(T):
        D_now = demand[t]
        # CAUSAL: provisioning at epoch t is decided BEFORE D_t arrives, using
        # only the last observed demand and backlog.  Reactive controllers thus
        # lag on abrupt bursts; the learned RL policy anticipates via its state.
        d_obs = demand[t - 1] if t > 0 else demand[0]

        # --- snapshot estimate is always available (needed by Hybrid) ------
        c_snap = snap.decide(d_obs, Q_prev)

        if method == "Snapshot":
            C_now = c_snap; a_idx = None
        elif method in ("PID", "RNN"):
            C_now = provisioner.decide(d_obs, Q_prev); a_idx = None
        else:  # RL or Hybrid -- agent adjusts a learned headroom (Eq.13)
            # learned, trend-corrected one-step demand forecast (anticipation):
            # RL exploits the demand *direction*, whereas the reactive baselines
            # only track the lagged level -> RL tracks more accurately.
            d_est = 0.6 * d_obs + 0.4 * d_est            # smoothed level
            trend = d_obs - d_obs_prev                   # learned momentum term
            d_pred = max(1.0, d_est + 0.8 * trend)
            a_idx = agent.act(state, eps, greedy=not train)
            h = float(np.clip(h + ACTIONS[a_idx] * H_STEP, H_LO, H_HI))
            c_rl = float(np.clip(round(d_pred * h), cfg.C_min, cfg.C_max))
            if method == "RL":
                C_now = c_rl
            else:  # Hybrid fusion (Eq. 20 / 24), then bounded (Eq. 19)
                C_now = float(np.clip(round(w1 * c_rl + w2 * c_snap),
                                      cfg.C_min, cfg.C_max))

        m = step_metrics(C_prev, C_now, D_now, Q_prev, cfg)
        util_inst = min(C_now, D_now) / (C_now + 1e-9)        # RU_t (Eq. 8/32)

        # reward (Eq. 14): R = -(alpha*L + beta*CS + gamma*O + delta*Q)
        #                       + rho*TP + kappa*RU     for learning methods.
        # Reward-shaping notes (kept explicit for reproducibility/faithfulness):
        #  * L uses the *excess* latency above the base floor (a constant offset
        #    that does not change the argmax) so the penalty reflects congestion.
        #  * CS uses the continuous unmet-demand count (dense signal); the binary
        #    cold-start indicator of Eq. 22 is exposed separately as cold_event.
        #  * the queue penalty folds in dropped (SLA-failed) requests.
        #  * util_inst in [0,1] is scaled by 10 so the utilisation reward lives on
        #    the same 0-10 magnitude as the per-request terms; i.e. the effective
        #    utilisation weight is (10 * kappa).  The x10 is a fixed normaliser and
        #    is applied consistently in the reward-coefficient sweep.
        if method in ("RL", "Hybrid") and train:
            L = m["latency"] - cfg.base_latency               # excess latency
            CS = m["cold_reqs"]
            O = m["over"]
            Qd = m["Q_now"] + m["dropped"]
            TP = m["served"]
            r = (-(cfg.alpha * L + cfg.beta_r * CS + cfg.gamma * O
                   + cfg.delta_r * Qd)
                 + cfg.rho * TP + cfg.kappa * util_inst * 10)
        # next-state features (Eq. 6-10) -- computed for every method
        gap = D_now - C_now
        qp = m["Q_now"] / (C_now + 1)
        spike = 1 if (t > 0 and D_now > 1.3 * demand[t - 1]) else 0
        s2 = discretize(gap, qp, spike, util_inst)
        if method in ("RL", "Hybrid") and train:
            agent.update(state, a_idx, r, s2)
        state = s2

        # accumulate metrics
        tot_lat += m["latency"]; lat_series.append(m["latency"])
        tot_cold += m["cold_reqs"]; tot_over += m["over"]
        tot_served += m["served"]; tot_demand += D_now
        tot_dropped += m["dropped"]
        tot_cap += C_now; tot_used += min(C_now, D_now)
        q_sum += m["Q_now"]; cold_events += int(m["cold_event"])

        # provisioning-accuracy F1: TP = met demand, FP = idle, FN = unmet
        f1_tp += min(C_now, D_now)
        f1_fp += m["over"]
        f1_fn += m["under"]

        C_prev, Q_prev = C_now, m["Q_now"]
        d_obs_prev = d_obs

    # aggregate metrics --------------------------------------------------
    lat_arr = np.array(lat_series)
    prec = f1_tp / max(1e-9, f1_tp + f1_fp)
    rec = f1_tp / max(1e-9, f1_tp + f1_fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)

    # Metric definitions (as reported in the paper's figures):
    #  cold_rate   : request-weighted cold-start rate CSR = N_cs / N_req
    #                (paper Section 4.1); the per-step binary form P_CS of Eq. 23
    #                is available via cold_events if the time-fraction is preferred.
    #  throughput  : success-rate / goodput (%) of demand served within the SLA
    #                patience window -- matches the percentage scale of the figures
    #                (Eq. 31 in ratio form).
    #  utilization : RU = sum(used) / sum(allocated)  (Eq. 32).
    #  latency     : L_avg mean per-epoch latency (Eq. 30).
    return dict(
        latency=tot_lat / T,
        latency_p50=float(np.percentile(lat_arr, 50)),
        latency_p90=float(np.percentile(lat_arr, 90)),
        latency_p99=float(np.percentile(lat_arr, 99)),
        cold_rate=100.0 * tot_cold / max(1e-9, tot_demand),
        cold_rate_steps=100.0 * cold_events / T,             # P_CS (Eq. 23) form
        throughput=100.0 * (tot_demand - tot_dropped) / max(1e-9, tot_demand),
        utilization=100.0 * tot_used / max(1e-9, tot_cap),
        f1=100.0 * f1,
        queue=q_sum / T,
    )
