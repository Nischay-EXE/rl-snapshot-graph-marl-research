"""
Graphviz conceptual diagrams for the RL-Snapshot paper (the diagrams the paper
currently lacks — it only has pseudocode):

  fig23  Hybrid RL-Snapshot framework architecture
  fig24  Algorithm 1 decision-epoch flowchart
  fig25  MDP agent-environment interaction loop

Renders PNG + PDF into ./figures using the system Graphviz `dot` engine.
"""
import os
# make the Graphviz engine discoverable
for p in (r"C:\Program Files\Graphviz\bin", r"C:\Program Files (x86)\Graphviz\bin"):
    if os.path.isdir(p):
        os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")
import graphviz

FIG = "figures"
os.makedirs(FIG, exist_ok=True)

# palette (matches the plots)
C_RL = "#d62728"; C_SNAP = "#1f77b4"; C_HYB = "#9467bd"
C_ENV = "#2f2f2f"; C_FEAT = "#ff7f0e"; C_BG = "#f7f7f9"


def emit(g, name):
    for fmt in ("png", "pdf"):
        g.render(filename=f"{FIG}/{name}", format=fmt, cleanup=True)
    print("  saved", name)


# --------------------------------------------------------------------------- #
#  FIG 23 : framework architecture                                            #
# --------------------------------------------------------------------------- #
def fig_architecture():
    g = graphviz.Digraph("arch", graph_attr={
        "rankdir": "TB", "splines": "spline", "nodesep": "0.4",
        "ranksep": "0.5", "bgcolor": "white", "fontname": "Helvetica",
        "label": "Proposed Hybrid RL-Snapshot Provisioning Framework",
        "labelloc": "t", "fontsize": "18"})
    g.attr("node", fontname="Helvetica", fontsize="12", style="filled",
           color="#333333", penwidth="1.2")
    g.attr("edge", fontname="Helvetica", fontsize="10", color="#444444",
           penwidth="1.4")

    g.node("wl", "Workload Traces\n(Bursty / Periodic / Mixed)\n10,000 invocations",
           shape="folder", fillcolor="#eef2ff")
    g.node("feat", "Feature Engineering\nMin-Max norm. (Eq.4), MA smoothing (Eq.5)\n"
                   "Gap, QP, RU, Spike (Eq.6-10)",
           shape="box", style="filled,rounded", fillcolor="#ffe9d6")

    # RL branch
    with g.subgraph(name="cluster_rl") as c:
        c.attr(label="Reinforcement-Learning Component (long-term optimisation)",
               style="rounded,filled", color=C_RL, fillcolor="#fdeaea",
               fontcolor=C_RL, fontsize="12")
        c.node("state", "MDP State  S_t (Eq.12)\n{D, Q, C, RU, Gap, QP, Spike}",
               shape="box", fillcolor="#ffffff")
        c.node("q", "Q-Learning policy\nepsilon-greedy action A_t (Eq.13,16)\n"
                    "TD update (Eq.15), reward R_t (Eq.14)",
               shape="box", fillcolor="#ffffff")
        c.node("crl", "C_RL  (RL allocation)", shape="box", fillcolor="#fdd",
               color=C_RL)
        c.edge("state", "q"); c.edge("q", "crl")

    # Snapshot branch
    with g.subgraph(name="cluster_sn") as c:
        c.attr(label="Snapshot-Assisted Component (reactive responsiveness)",
               style="rounded,filled", color=C_SNAP, fillcolor="#eaf1fb",
               fontcolor=C_SNAP, fontsize="12")
        c.node("ewma", "EWMA Estimate (Eq.17)\nC_snap = b*D + (1-b)*C_snap",
               shape="box", fillcolor="#ffffff")
        c.node("queue", "Queue Adjustment (Eq.18)\nC_snap += d*Q",
               shape="box", fillcolor="#ffffff")
        c.node("csn", "C_snap  (snapshot allocation)", shape="box",
               fillcolor="#dde9fb", color=C_SNAP)
        c.edge("ewma", "queue"); c.edge("queue", "csn")

    g.node("fuse", "Weighted Decision Fusion (Eq.20-21)\n"
                   "C_final = w1*C_RL + w2*C_snap\n"
                   "Adaptive:  w1 = min(0.9, e/E),  w2 = 1 - w1",
           shape="box", style="filled,bold", fillcolor="#efe6fb", color=C_HYB,
           penwidth="2.2", fontcolor="#3a1d6e")
    g.node("bound", "Provisioning Constraint (Eq.19)\nC_min <= C_final <= C_max",
           shape="box", style="filled,rounded", fillcolor="#f0f0f0")
    g.node("plat", "Serverless Platform\n(active container pool)",
           shape="cylinder", fillcolor="#e9e9e9")
    g.node("met", "Performance Metrics\nLatency, Cold-start, Throughput,\n"
                  "Utilisation, F1 (Eq.30-32)",
           shape="note", fillcolor="#eafbea")

    g.edge("wl", "feat")
    g.edge("feat", "state"); g.edge("feat", "ewma")
    g.edge("crl", "fuse"); g.edge("csn", "fuse")
    g.edge("fuse", "bound"); g.edge("bound", "plat"); g.edge("plat", "met")
    # feedback loop
    g.edge("plat", "feat", label="  next state + reward (feedback)",
           style="dashed", color=C_RL, constraint="false")
    emit(g, "fig23_framework_architecture")


# --------------------------------------------------------------------------- #
#  FIG 24 : Algorithm 1 flowchart                                             #
# --------------------------------------------------------------------------- #
def fig_flowchart():
    g = graphviz.Digraph("flow", graph_attr={
        "rankdir": "TB", "bgcolor": "white", "fontname": "Helvetica",
        "nodesep": "0.35", "ranksep": "0.45",
        "label": "Algorithm 1 — Hybrid RL-Snapshot Provisioning (per decision epoch)",
        "labelloc": "t", "fontsize": "16"})
    g.attr("node", fontname="Helvetica", fontsize="11", style="filled")
    g.attr("edge", fontname="Helvetica", fontsize="10", color="#444444")

    g.node("s", "Start", shape="oval", fillcolor="#d7f0d7")
    g.node("init", "Initialise Q-table, snapshot state,\nsystem parameters",
           shape="box", fillcolor="#ffffff")
    g.node("obs", "Observe state S_t\n(Gap, QP, RU, Spike)", shape="box",
           fillcolor="#eef2ff")
    g.node("act", "Select action A_t via epsilon-greedy (Eq.16)", shape="box",
           fillcolor="#fdeaea")
    g.node("rew", "Compute reward R_t (Eq.14);\nupdate Q-values (Eq.15)",
           shape="box", fillcolor="#fdeaea")
    g.node("snap", "Estimate snapshot allocation\nC_snap (Eq.17-18)", shape="box",
           fillcolor="#eaf1fb")
    g.node("fuse", "Fuse:  C_final = w1*C_RL + w2*C_snap  (Eq.20)\n"
                   "w1 = min(0.9, e/E)", shape="box", fillcolor="#efe6fb",
           color=C_HYB, penwidth="2")
    g.node("bound", "Apply bounds  C_min <= C_final <= C_max  (Eq.19)",
           shape="box", fillcolor="#f0f0f0")
    g.node("apply", "Provision containers;\nadvance environment", shape="box",
           fillcolor="#e9e9e9")
    g.node("chk", "Episode / training\ncomplete?", shape="diamond",
           fillcolor="#fff6cc")
    g.node("end", "Return hybrid provisioning policy", shape="oval",
           fillcolor="#d7f0d7")

    for a, b in (("s", "init"), ("init", "obs"), ("obs", "act"), ("act", "rew"),
                 ("rew", "snap"), ("snap", "fuse"), ("fuse", "bound"),
                 ("bound", "apply"), ("apply", "chk")):
        g.edge(a, b)
    g.edge("chk", "end", label="  yes")
    g.edge("chk", "obs", label="  no (next epoch)", constraint="false",
           color=C_RL, style="dashed")
    emit(g, "fig24_algorithm_flowchart")


# --------------------------------------------------------------------------- #
#  FIG 25 : MDP interaction loop                                              #
# --------------------------------------------------------------------------- #
def fig_mdp():
    g = graphviz.Digraph("mdp", graph_attr={
        "rankdir": "LR", "bgcolor": "white", "fontname": "Helvetica",
        "ranksep": "1.4", "label": "MDP Formulation of the Provisioning Problem",
        "labelloc": "t", "fontsize": "16"})
    g.attr("node", fontname="Helvetica", fontsize="12", style="filled")
    g.attr("edge", fontname="Helvetica", fontsize="11", color="#444444",
           penwidth="1.5")

    g.node("agent", "RL Agent\n(policy pi, Q-table)\nActions A_t in {-1,0,+1}",
           shape="box", style="filled,rounded", fillcolor="#fdeaea", color=C_RL,
           penwidth="1.6")
    g.node("env", "Environment\n(Serverless Platform)\nnon-stationary demand D_t",
           shape="box", style="filled,rounded", fillcolor="#e9e9e9", color=C_ENV,
           penwidth="1.6")

    g.edge("agent", "env", label="  action A_t\n  (scale down/keep/up)")
    g.edge("env", "agent", label="  next state S_{t+1} (Eq.12)\n"
                                 "  reward R_t (Eq.14)", color=C_SNAP)
    emit(g, "fig25_mdp_loop")


def main():
    print("Graphviz diagrams...")
    fig_architecture()
    fig_flowchart()
    fig_mdp()
    print("Diagrams done.")


if __name__ == "__main__":
    main()
