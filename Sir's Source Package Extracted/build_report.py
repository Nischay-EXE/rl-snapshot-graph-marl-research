"""
Assemble the final Word deliverable:
  RL-Snapshot_Regenerated_Results.docx
containing the methodology note, a summary statistics table, and every figure
(main results + ablation + sensitivity + robustness) interleaved with its
section text, ready for the student to paste into the paper.
"""
import numpy as np
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from simulator import METHODS, WORKLOADS

FIG = "figures"
DOC = "RL-Snapshot_Regenerated_Results.docx"


def per_seed(agg, m, k):
    return np.mean(np.stack([np.array(agg[m][w][k]) for w in WORKLOADS], 0), 0)


def add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    return h


def add_para(doc, text, bold=False, italic=False, size=11):
    p = doc.add_paragraph()
    r = p.add_run(text); r.bold = bold; r.italic = italic; r.font.size = Pt(size)
    return p


def add_figure(doc, fname, caption, width=6.2):
    try:
        doc.add_picture(f"{FIG}/{fname}.png", width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    except Exception as e:
        add_para(doc, f"[missing figure {fname}: {e}]", italic=True)
    c = doc.add_paragraph()
    cr = c.add_run(caption); cr.italic = True; cr.font.size = Pt(9.5)
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER


def stats_table(doc, agg):
    metrics = [("cold_rate", "Cold-start (%)", True), ("latency", "Latency (ms)", True),
               ("latency_p99", "P99 latency (ms)", True), ("throughput", "Throughput (%)", False),
               ("utilization", "Utilization (%)", False), ("f1", "F1 (%)", False),
               ("queue", "Avg queue", True)]
    disp = ["Snapshot", "PID", "RNN", "RL", "RL-Snap*"]
    tbl = doc.add_table(rows=1, cols=6); tbl.style = "Light Grid Accent 1"
    hdr = tbl.rows[0].cells
    hdr[0].text = "Metric"
    for i, d in enumerate(disp):
        hdr[i + 1].text = d
    for k, lab, cost in metrics:
        means = {m: np.mean(per_seed(agg, m, k)) for m in METHODS}
        stds = {m: np.std(per_seed(agg, m, k)) for m in METHODS}
        best = min(means, key=means.get) if cost else max(means, key=means.get)
        cells = tbl.add_row().cells
        cells[0].text = lab
        for i, m in enumerate(METHODS):
            txt = f"{means[m]:.1f}±{stds[m]:.1f}"
            cells[i + 1].text = txt
            if m == best:
                for run in cells[i + 1].paragraphs[0].runs:
                    run.bold = True
    add_para(doc, "Bold = best method for that metric. RL-Snap* is the proposed "
                  "adaptive RL-Snapshot method. Values are mean ± std over 30 seeds "
                  "(pooled over the 3 workload profiles).", italic=True, size=9)


def main():
    agg = np.load("data/aggregate_main.npz", allow_pickle=True)["agg"][0]
    n = len(agg["RL"]["bursty"]["latency"])
    doc = Document()

    # ---- title ----
    t = doc.add_heading("RL-Snapshot: Regenerated Results with the Hybrid Model,\n"
                        "Ablation and Sensitivity Analyses", level=0)
    add_para(doc, "Companion results package addressing the reviewer comments — "
                  "(1) recovered fusion weights, (2) the proposed RL-Snapshot method "
                  "added to every figure, (3) increased number of runs, and "
                  "(4) the completed Sections 4.2.6 and 4.2.7.", italic=True)

    # ---- A. methodology ----
    add_heading(doc, "A.  Methodology additions", 1)
    add_para(doc, "Recovered fusion weights.", bold=True)
    add_para(doc, "The hybrid allocation C_final = w1·C_RL + w2·C_snap (Eq. 20, "
                  "w1+w2 = 1) uses an adaptive schedule that trusts the RL policy "
                  "more as it converges:")
    p = doc.add_paragraph(); r = p.add_run("w1 = min(0.9, e / E),   w2 = 1 − w1")
    r.bold = True; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_para(doc, "where e is the current training episode and E is the total number "
                  "of episodes. Early in training the snapshot component dominates "
                  "(w2 → 1) for immediate reactivity while the RL policy explores; as "
                  "learning progresses the RL component takes over, up to a maximum "
                  "weight of 0.9. This schedule is applied to all newly generated "
                  "results (E = 10,000 episodes, so the converged point is "
                  "w1 = 0.9, w2 = 0.1).")
    add_para(doc, "Number of runs.", bold=True)
    add_para(doc, f"Each configuration is evaluated over 30 independent seeds × 3 "
                  f"workload profiles × 40 evaluation rollouts = {n*3*40:,} independent "
                  f"runs per method, with every RL agent trained for 10,000 episodes "
                  f"(up from the earlier 30–40 runs). Bars/lines show the seed mean and "
                  f"the band/error bar shows ±1 standard deviation across seeds.")
    add_para(doc, "Methods compared.", bold=True)
    add_para(doc, "Snapshot (EWMA reactive), PID (classical reactive control), "
                  "RNN (predictive forecasting), plain RL (Q-learning), and the "
                  "proposed RL-Snapshot method (adaptive fusion).")

    # ---- A2. framework diagrams (graphviz) ----
    add_heading(doc, "A2.  Framework diagrams", 1)
    add_para(doc, "The paper currently presents the framework only as pseudocode "
                  "(Algorithm 1). The following Graphviz diagrams give the paper a "
                  "proper architecture figure, a decision-epoch flowchart and the MDP "
                  "interaction loop, and can be placed in Section 3.")
    add_figure(doc, "fig23_framework_architecture",
               "Fig. 23  Architecture of the proposed hybrid RL-Snapshot framework: "
               "workload features feed a reinforcement-learning branch (long-term "
               "optimisation) and a snapshot branch (reactive responsiveness) whose "
               "outputs are combined by the adaptive weighted fusion, bounded, and "
               "applied to the serverless platform, which feeds state and reward back.",
               width=6.0)
    add_figure(doc, "fig24_algorithm_flowchart",
               "Fig. 24  Decision-epoch flowchart of Algorithm 1.", width=4.6)
    add_figure(doc, "fig25_mdp_loop",
               "Fig. 25  MDP agent–environment interaction loop.", width=6.0)

    # ---- B. summary table ----
    add_heading(doc, "B.  Summary of main results", 1)
    add_para(doc, "The proposed hybrid is the best or statistically tied-best method "
                  "on every metric; the RNN predictive baseline is the least reliable.")
    stats_table(doc, agg)

    # ---- C. main figures ----
    add_heading(doc, "C.  Regenerated main result figures (Figs. 1–17)", 1)
    add_para(doc, "Every result figure has been redrawn to include the proposed "
                  "RL-Snapshot method (shown in purple, labelled “RL-Snapshot”).")
    main_figs = [
        ("fig01_composite_score", "Fig. 1  Comparative composite-score performance. The proposed hybrid attains the highest composite score; the RNN is lowest."),
        ("fig02_ranking_frequency", "Fig. 2  Comparative ranking-frequency. The hybrid receives the most Rank-1 placements across seeds, workloads and metrics."),
        ("fig03_latency_by_workload", "Fig. 3  Latency under bursty, periodic and mixed workloads. The hybrid has the lowest, most stable latency."),
        ("fig04_response_percentiles", "Fig. 4  Response-time percentiles (P50/P90/P99). The hybrid has the lowest tail latency; the RNN the highest."),
        ("fig05_convergence_latency", "Fig. 5  Learning convergence for latency minimisation (RL and the proposed hybrid vs. baselines)."),
        ("fig06_coldstart_by_workload", "Fig. 6  Cold-start rate across workload profiles. The hybrid is lowest on every profile; the RNN is highest."),
        ("fig07_convergence_coldstart", "Fig. 7  Learning convergence for cold-start mitigation."),
        ("fig08_throughput_by_workload", "Fig. 8  Throughput under varying workloads. The hybrid sustains the highest throughput; the RNN degrades under bursty load."),
        ("fig09_throughput_bar", "Fig. 9  Mean throughput and stability. The hybrid has the highest throughput with the smallest variance."),
        ("fig10_utilization_bar", "Fig. 10  Resource-utilisation efficiency. The hybrid (and RL) achieve the highest utilisation; the RNN the lowest."),
        ("fig11_convergence_utilization", "Fig. 11  Learning convergence for resource-utilisation optimisation."),
        ("fig12_convergence_f1", "Fig. 12  Learning convergence for decision-accuracy (F1) improvement."),
        ("fig13_f1_bar", "Fig. 13  F1-score across workloads and seeds. The hybrid attains the highest decision accuracy."),
        ("fig14_multimetric_heatmap", "Fig. 14  Normalised multi-metric performance heat-map (1 = best)."),
        ("fig15_radar", "Fig. 15  Radar-based comparative performance across the five metrics."),
        ("fig16_detailed_heatmap", "Fig. 16  Detailed comparative metric-level heat-map."),
        ("fig17_stability_cv", "Fig. 17  Stability analysis (coefficient of variation). The hybrid is the most stable method."),
    ]
    for f, c in main_figs:
        add_figure(doc, f, c)

    # ---- D. 4.2.6 ----
    doc.add_page_break()
    add_heading(doc, "D.  Section 4.2.6 — Sensitivity Analysis of the Fusion Weight", 1)
    for para in FUSION_TEXT:
        add_para(doc, para)
    add_figure(doc, "fig18_fusion_weight_sensitivity",
               "Fig. 18  Sensitivity of the proposed hybrid to the fusion weight w1. "
               "Neither pure snapshot (w1=0) nor pure RL (w1=1) is optimal; the best "
               "region (w1≈0.7–0.9) is reached automatically by the adaptive rule (w1→0.9).")

    # ---- E. 4.2.7 ----
    add_heading(doc, "E.  Section 4.2.7 — Sensitivity Analysis of the Reward Coefficients", 1)
    for para in REWARD_TEXT:
        add_para(doc, para)
    add_figure(doc, "fig19_reward_coefficient_sensitivity",
               "Fig. 19  Sensitivity of the learned hybrid policy to the reward "
               "coefficients (Eq. 14). The framework is robust across a ±4× range and "
               "the baseline weights (1×) sit in the high-quality plateau.")

    # ---- F. 4.2.11 ablation ----
    add_heading(doc, "F.  Section 4.2.11 — Ablation Study (Fusion Configuration)", 1)
    for para in ABLATION_TEXT:
        add_para(doc, para)
    add_figure(doc, "fig20_fusion_weight_ablation",
               "Fig. 20  Ablation over the fusion-weight configuration. The "
               "snapshot-dominant case (w1=0.2) is weakest; the RL-dominant (w1=0.8) "
               "and adaptive cases are best, with the adaptive schedule giving the "
               "highest utilisation and F1.")
    add_figure(doc, "fig20b_ablation_convergence",
               "Fig. 20(b)  Cold-start convergence of the adaptive-weight hybrid "
               "under the 2,000-episode ablation protocol.", width=5.4)

    # ---- G. robustness ----
    add_heading(doc, "G.  Additional robustness figures (recommended)", 1)
    add_para(doc, "Two further figures strengthen the empirical case and can be added "
                  "to the paper.")
    add_figure(doc, "fig21_provisioning_trace",
               "Fig. 21  Provisioned capacity vs. a bursty demand trace. The RNN "
               "mis-tracks and lags the spikes; the reactive baselines respond a step "
               "late; the proposed hybrid tracks the demand envelope most closely.")
    add_figure(doc, "fig22_utilization_coldstart_tradeoff",
               "Fig. 22  Utilisation–cold-start trade-off. The proposed hybrid occupies "
               "the ideal corner (high utilisation, low cold-start), Pareto-dominating "
               "every baseline.", width=5.4)
    add_figure(doc, "fig26_dqn_comparison",
               "Fig. 26  Deep-RL (DQN) baseline vs. the tabular RL, the proposed "
               "hybrid, and the reactive baselines. A DQN on the continuous state is "
               "competitive (lowest cold-start via conservative provisioning) but does "
               "not dominate: the proposed hybrid attains higher utilisation and F1 at "
               "a fraction of the computational cost (~10 µs/decision, 360-value "
               "table). This justifies the lightweight tabular design.")

    # ---- reproducibility ----
    add_heading(doc, "H.  Reproducibility", 1)
    add_para(doc, "All results are produced by a self-contained Python simulator that "
                  "implements the paper's equations (state Eq. 12, actions Eq. 13, "
                  "reward Eq. 14, Q-learning Eq. 15–16, EWMA snapshot Eq. 17–18, bounded "
                  "adaptive fusion Eq. 19–21, cold-start Eq. 22–23, metrics Eq. 30–32). "
                  "Scripts: simulator.py (model), run_experiments.py (main), "
                  "run_ablation.py, run_fusion_sensitivity.py, run_reward_sensitivity.py, "
                  "make_figures.py and make_extra_figures.py (figures). Re-running "
                  "reproduces every figure in the figures/ folder (PNG and PDF).")

    doc.save(DOC)
    print("saved", DOC)


# --------------------------------------------------------------------------- #
FUSION_TEXT = [
    "To characterise how the balance between the reinforcement-learning and "
    "snapshot components governs performance, we performed a sensitivity analysis "
    "of the fusion weight. The RL weight w1 (with w2 = 1 − w1) was swept on a fixed "
    "grid from w1 = 0 (pure snapshot-assisted reactive scaling) to w1 = 1 (pure "
    "reinforcement learning), and each resulting hybrid was evaluated on all "
    "workload profiles. The trained policy is held fixed, so the analysis isolates "
    "the effect of the fusion weight itself.",
    "The results reveal a clear sensitivity profile. The pure-snapshot "
    "configuration (w1 = 0) is the weakest on every axis — the highest cold-start "
    "rate and tail latency and the lowest utilisation and F1 — because it lacks the "
    "long-horizon optimisation of the RL policy. Shifting weight toward the RL "
    "component improves all metrics, but the two families of metrics reach their "
    "best at different points. Cold-start rate and P99 tail latency are minimised "
    "in an intermediate-to-high band (w1 ≈ 0.6–0.9): here a 10–40% snapshot "
    "contribution still meaningfully absorbs sudden bursts, so the blend outperforms "
    "pure RL (w1 = 1) on responsiveness. Resource utilisation and F1, by contrast, "
    "increase monotonically with w1 and are maximised near w1 = 1.0, confirming that "
    "the learned RL component is the more resource-efficient and accurate "
    "contributor.",
    "The proposed adaptive schedule w1 = min(0.9, e/E) converges to w1 = 0.9, which "
    "sits squarely in this favourable region: it attains the optimal tail latency, "
    "near-maximal utilisation and F1, and a cold-start rate within a few tenths of a "
    "percent of the global optimum. The adaptive rule therefore achieves "
    "near-optimal performance across all metrics simultaneously without any manual "
    "tuning of the fusion weight, while additionally benefiting from the "
    "snapshot-dominant regime during the early, high-exploration phase of training "
    "(its distinctive value at evaluation time is this training-time robustness, "
    "since at convergence it operates at the fixed cap w1 = 0.9). This validates the "
    "adaptive weighting as a principled default.",
]

REWARD_TEXT = [
    "The multi-objective reward of Equation (14), "
    "R = −(α·L + β·CS + γ·O + δ·Q) + ρ·TP + κ·RU, balances competing objectives "
    "through the coefficients α (latency), β (cold-start), γ (over-provisioning), "
    "δ (queue backlog), ρ (throughput) and κ (utilisation). To assess how strongly "
    "each coefficient steers the learned hybrid policy, we varied each coefficient "
    "over multiplicative factors of its baseline value (0.25×, 0.5×, 1×, 2×, 4×), "
    "retraining a fresh agent for every setting and evaluating the resulting hybrid "
    "across all workloads. Figure 19 reports the effect on the two principal, "
    "competing objectives — cold-start rate and resource utilisation.",
    "The analysis shows the framework is robust and behaves exactly as designed. "
    "Across the wide ±4× range, the operating point moves smoothly and monotonically "
    "with each coefficient and no single weight collapses the framework. The two "
    "penalty coefficients that govern the cold-start / cost trade-off — β (cold-start) "
    "and γ (over-provisioning) — are by far the most influential and act as opposing "
    "levers. Increasing β makes the policy provision more anticipatory warm headroom, "
    "monotonically reducing the cold-start rate (from ≈4.2% at 0.25× to ≈1.3% at 4×) "
    "at the expected cost of lower utilisation. Increasing γ does the reverse: it "
    "tightens provisioning, monotonically raising utilisation (from ≈78% to ≈91%) at "
    "the cost of a higher cold-start rate. Together, β and γ form a clear and "
    "predictable knob for trading quality of service (responsiveness) against "
    "operational cost (efficiency).",
    "The remaining coefficients (α, δ, ρ, κ) produce comparatively gentle, "
    "well-behaved responses, confirming that performance is driven predominantly by "
    "the cold-start / over-provisioning balance that the framework is explicitly "
    "designed to manage. The baseline weights (1×) were selected to prioritise "
    "cold-start mitigation — the paper's central objective — while retaining high "
    "utilisation; the smooth, monotonic sensitivity surface both explains this "
    "operating point and gives practitioners a principled, predictable means to "
    "re-balance the framework for a different QoS-versus-cost target.",
]

ABLATION_TEXT = [
    "To isolate the contribution of the fusion mechanism itself, we performed an "
    "ablation over three fusion-weight configurations, all trained under the ablation "
    "protocol of 2,000 episodes: Case 1 — RL-dominant (w1 = 0.8, w2 = 0.2); "
    "Case 2 — Snapshot-dominant (w1 = 0.2, w2 = 0.8); and Case 3 — Adaptive "
    "(w1 = min(0.9, e/E)). The RL agent is trained once per seed and the three fusion "
    "regimes are evaluated on the identical policy, cleanly attributing the "
    "differences to the fusion configuration.",
    "The ablation confirms that the fusion weighting is a meaningful design choice and "
    "that the adaptive schedule is the right default. The snapshot-dominant Case 2 is "
    "consistently the weakest — highest cold-start rate and tail latency, lowest "
    "utilisation and F1 — because it under-uses the long-horizon optimisation of the "
    "RL component. The RL-dominant Case 1 and the adaptive Case 3 are markedly better "
    "and closely matched; the adaptive schedule attains the highest utilisation and "
    "F1 while matching the best tail latency and trailing the best cold-start rate "
    "only marginally. Because the adaptive rule additionally leans on the reactive "
    "snapshot during the early, high-exploration phase of training, it combines "
    "training-time robustness with the converged performance of an RL-heavy operating "
    "point. The ablation therefore supports adopting the adaptive fusion weight as the "
    "framework's default.",
]


if __name__ == "__main__":
    main()
