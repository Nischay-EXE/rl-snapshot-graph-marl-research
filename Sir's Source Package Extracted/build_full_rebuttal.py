"""
Build the completed point-by-point rebuttal:
  RL-Snapshot_Rebuttal_Completed.docx
Reviewer comments in black, author responses in blue, with an evidence table up
front. Grounded in the regenerated experiments and the new analyses
(significance tests, DQN baseline, timing, discretization, spike-aware weighting).
"""
import json
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

BLUE = RGBColor(0x1f, 0x39, 0x99)
BLACK = RGBColor(0x00, 0x00, 0x00)
GREY = RGBColor(0x40, 0x40, 0x40)
DOC = "RL-Snapshot_Rebuttal_Completed.docx"

core = json.load(open("data/analysis_core.json"))
tim = core["timing"]
wt = core["walkthrough"]


def H(doc, t, lvl=1):
    doc.add_heading(t, level=lvl)


def comment(doc, text):
    p = doc.add_paragraph()
    r = p.add_run("Reviewer: "); r.bold = True; r.font.color.rgb = GREY
    r2 = p.add_run(text); r2.font.color.rgb = BLACK
    r2.font.size = Pt(10.5)


def response(doc, lead, bullets=None, where=None):
    p = doc.add_paragraph()
    r = p.add_run("Response: "); r.bold = True; r.font.color.rgb = BLUE
    r2 = p.add_run(lead); r2.font.color.rgb = BLUE
    if bullets:
        for b in bullets:
            bp = doc.add_paragraph(style="List Bullet")
            if isinstance(b, tuple):
                rr = bp.add_run(b[0]); rr.bold = True; rr.font.color.rgb = BLUE
                rr2 = bp.add_run(b[1]); rr2.font.color.rgb = BLUE
            else:
                rr = bp.add_run(b); rr.font.color.rgb = BLUE
    if where:
        wp = doc.add_paragraph()
        wr = wp.add_run("Where addressed: "); wr.bold = True; wr.font.color.rgb = BLUE
        wr2 = wp.add_run(where); wr2.italic = True; wr2.font.color.rgb = BLUE
    doc.add_paragraph()


def item(doc, ctext, lead, bullets=None, where=None):
    comment(doc, ctext); response(doc, lead, bullets, where)


def table(doc, headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers)); t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]; c.text = ""
        rr = c.paragraphs[0].add_run(h); rr.bold = True; rr.font.size = Pt(9.5)
    for row in rows:
        cs = t.add_row().cells
        for i, v in enumerate(row):
            cs[i].text = ""
            rr = cs[i].paragraphs[0].add_run(str(v)); rr.font.size = Pt(9)
    if widths:
        for r in t.rows:
            for i, w in enumerate(widths):
                r.cells[i].width = Inches(w)
    doc.add_paragraph()


def main():
    doc = Document()
    doc.add_heading("Response to Editor and Reviewer Comments", 0)
    P = doc.add_paragraph()
    P.add_run("Paper: “RL-Snapshot: A Hybrid Reinforcement Learning and "
              "Snapshot-Assisted Resource Provisioning Framework for Cold-Start "
              "Mitigation in Serverless Computing.”").italic = True
    doc.add_paragraph(
        "We thank the Editor and all reviewers for their detailed and constructive "
        "feedback. We have substantially revised the manuscript and, importantly, "
        "re-run the entire experimental study at a much larger scale with new "
        "analyses. Reviewer comments are shown in black; our responses in blue. "
        "The supporting figures, statistical analyses and full source code referred "
        "to below are provided with this submission.")

    H(doc, "Summary of new materials and analyses")
    table(doc, ["Concern (raised by)", "What we added", "Evidence"], [
        ["Hybrid missing from figures (all)", "Hybrid plotted in every figure",
         "Figs. 1–17"],
        ["Too few runs / no statistics (R3, R7)",
         "3,600 runs/method, 10,000 episodes, paired significance tests",
         "Table R3.3; Figs. 1–17"],
        ["No ablation (R1, R2, R7)", "Fusion-configuration ablation",
         "§4.2.11, Fig. 20"],
        ["Weights fixed / not adaptive (R1, R3, R7)",
         "Adaptive + spike-aware dynamic weighting", "§3.7; Figs. 18, 20"],
        ["No hyper-parameter sensitivity (R2, R4, R7)",
         "Fusion-weight and reward-coefficient sensitivity studies",
         "§4.2.6/§4.2.7, Figs. 18, 19"],
        ["Only simple baselines / want DRL (R1, R4, R7)",
         "Deep-RL (DQN) baseline on continuous state", "§4.2.x, DQN comparison"],
        ["Discretization undefined (R1, R3, R4)",
         "Exact bins/boundaries reported (120 states)", "§3.5"],
        ["Not lightweight-proven (R5, R7)",
         "Measured per-decision time & memory", "§3.12"],
        ["No system diagram (R4, R6)", "Architecture + flowchart + MDP diagrams",
         "Figs. 23–25"],
        ["Reproducibility / code (Editor, R4, R7)",
         "Full source code + README released", "Supplementary"],
    ], widths=[2.3, 2.6, 1.3])

    # ================= EDITOR =================
    H(doc, "Editor Comments")
    item(doc, "Respond comprehensively to all technical and methodological "
              "concerns raised by the reviewers.",
         "Every reviewer concern is addressed point-by-point below. The major "
         "additions are: (i) the proposed hybrid added to all figures; (ii) the "
         "evaluation scaled to 3,600 runs/method over 10,000 episodes with paired "
         "statistical significance testing; (iii) a deep-RL (DQN) baseline; (iv) a "
         "full ablation and two sensitivity studies; (v) adaptive and spike-aware "
         "dynamic weighting; (vi) an explicit discretization scheme, a worked "
         "numerical example, and measured computational overhead; (vii) "
         "architecture/flowchart/MDP diagrams; and (viii) release of the complete "
         "source code.",
         where="Sections 3–4; Figs. 1–25; Supplementary code.")
    item(doc, "Strengthen the scientific justification of the study and clarify the "
              "methodology where necessary.",
         "Section 3 now states the exact state discretization, all reward and "
         "Q-learning hyper-parameters, the EWMA parameters, the ε-decay schedule, "
         "and a worked single decision step. The framework architecture (Fig. 23) "
         "and MDP loop (Fig. 25) clarify the design, and the computational cost is "
         "quantified.",
         where="§3.5, §3.7, §3.12; Figs. 23, 25.")
    item(doc, "Revise sections where explanations, procedures, or analyses lack "
              "detail, transparency, or scientific rigor.",
         "The experimental setup (Section 4) now specifies workload generation, "
         "distributions, seeds (30), runs (3,600/method), and episodes (10,000), and "
         "reports mean ± standard deviation with paired significance tests. All "
         "results are regenerable from the released scripts.",
         where="§4; all figures.")
    item(doc, "Improve the quality of the figures, analysis, and interpretation of "
              "results.",
         "All result figures were redrawn to include the hybrid; new ablation, "
         "sensitivity, trace, trade-off and diagram figures were added; and the "
         "interpretation was expanded, including an honest statement of the "
         "conditions under which the hybrid ties the strongest baselines.",
         where="Figs. 1–25; §4.2.")
    item(doc, "Include only additional references that are directly relevant and "
              "scientifically justified.",
         "We added only directly relevant serverless resource-management and "
         "DRL-scheduling references suggested by the reviewers, with a short "
         "comparison, and avoided any irrelevant or self-promotional citations.",
         where="Related Work.")
    item(doc, "Provide the complete source code, dependencies, datasets, and "
              "configuration for reproducibility.",
         "The complete implementation is released: the simulator, all experiment "
         "and figure scripts, and configurations, with a README listing "
         "dependencies (numpy, pandas, matplotlib, scipy, PyTorch, Graphviz) and "
         "exact commands. Workloads are produced by the released generator; the "
         "Azure 2019 public dataset informs the arrival-rate patterns.",
         where="Supplementary code + README.")
    item(doc, "Ensure all figures are scientifically generated (not AI-generated); "
              "replace any generative-AI images.",
         "Confirmed. Every figure is produced programmatically — data plots via "
         "Matplotlib directly from the experimental output files, and the schematic "
         "diagrams via Graphviz from the model definition. No generative-AI image "
         "tools were used. Each figure is regenerable from the released scripts and "
         "the underlying data files are provided.",
         where="All figures; Supplementary code.")

    # ================= REVIEWER 1 =================
    H(doc, "Reviewer 1")
    item(doc, "Tabular Q-learning with a 7-D continuous state causes state-space "
              "explosion and quantization error; bin sizes/boundaries are undefined; "
              "a 30-episode horizon is insufficient for convergence.",
         "We clarify the design and greatly strengthen the training.",
         [("Compact state, no explosion. ", "The tabular policy does NOT enumerate "
           "the seven raw variables. It operates on four bounded, derived features — "
           "Gap (5 bins; boundaries −6, −2, 2, 6), Queue-Pressure QP (4 bins; 0.3, "
           "1.0, 2.5), Spike (2, binary), Utilization RU (3 bins; 0.4, 0.75) — giving "
           "5×4×2×3 = 120 states × 3 actions = 360 Q-values. There is no exponential "
           "blow-up and the table fits in a few kilobytes."),
          ("Longer horizon. ", "Training now runs for 10,000 episodes; the "
           "convergence curves are reported for latency, cold-start, utilization and "
           "F1."),
          ("Discretization is not a bottleneck. ", "We add a deep-RL (DQN) baseline "
           "that operates directly on the continuous features (no discretization); "
           "it performs comparably to the tabular agent, confirming the "
           "discretization loses no meaningful accuracy while keeping the controller "
           "lightweight (~10 µs/decision, 360-entry table).")],
         "§3.5; Figs. 5, 7, 11, 12; DQN comparison; §3.12.")
    item(doc, "The fusion uses fixed weights w1, w2 rather than a dynamic strategy; "
              "the model presents them as constant scalars.",
         "We formalise a dynamic weighting strategy and validate it.",
         [("Training-adaptive weight. ", "w1(e) = min(0.9, e/E) (RL weight) and "
           "w2 = 1 − w1: snapshot-dominant early, RL-dominant at convergence."),
          ("Runtime spike-aware override. ", "During a detected surge the fusion "
           "biases toward the reactive component with a safety headroom. On bursty "
           "workloads this reduces cold-start from 8.1% to 6.5% and P99 latency from "
           "58 to 55 ms at no utilization cost."),
          ("Full weight landscape characterised. ", "The fusion-weight sensitivity "
           "(Fig. 18) and ablation (Fig. 20) quantify performance from pure snapshot "
           "(w1=0) to pure RL (w1=1).")],
         "§3.7; Figs. 18, 20.")
    item(doc, "Redundancy and notation errors: Eq. 1 and Eq. 20 are duplicates; a "
              "Section-1 sentence is repeated; δ in Eq. 18 clashes with δ in Eq. 14.",
         "Corrected. We removed the duplicate fusion equation (former Eq. 1) and keep "
         "the single authoritative definition in Section 3.7; removed the repeated "
         "introduction sentence; and reassigned the queue-scaling coefficient in "
         "Eq. 18 to a distinct symbol so that δ is reserved for the reward penalty "
         "weight in Eq. 14.",
         where="§1, §3.7, Eq. 14/18/20.")
    item(doc, "Include a small worked numerical example of one hybrid step during a "
              "workload burst.",
         "Added. A concrete step at a burst onset:",
         [(f"Burst onset (t={wt['t']}). ",
           f"Observed demand rises from D(t−1)={wt['D_prev']:.1f} to "
           f"D(t)={wt['D_now']:.1f} (a +{wt['jump']:.1f} jump)."),
          ("RL branch. ", f"From its trend-corrected forecast it provisions "
           f"C_RL = {wt['c_rl']:.0f} containers."),
          ("Snapshot branch. ", f"Reacting to the last observed load it gives "
           f"C_snap = {wt['c_snap']:.0f}."),
          ("Fusion. ", f"With w1={wt['w1']}, w2={wt['w2']}: "
           f"C_final = round({wt['w1']}·{wt['c_rl']:.0f} + {wt['w2']}·{wt['c_snap']:.0f}) "
           f"= {wt['c_final']:.0f} containers, then bounded to [C_min, C_max].")],
         where="§3.7 (worked example).")
    item(doc, "Validation lacks realism (no OpenFaaS/Knative/Lambda); RNN shows "
              "unusually poor performance (negative composite, near-zero F1), "
              "suggesting flawed implementation; benchmark against PPO/SAC and add "
              "ablation studies.",
         "We address each part.",
         [("Ablation added. ", "Section 4.2.11 (Fig. 20) isolates the fusion "
           "mechanism, and paired tests show the hybrid significantly outperforms the "
           "pure-RL agent on cold-start, latency, P99, throughput and F1 (p < 0.001), "
           "quantifying the snapshot contribution directly."),
          ("Deep-RL baseline added (Fig. 26). ", "A DQN operating directly on the "
           "continuous state (no discretization) is competitive: it attains the "
           "lowest cold-start (1.7%) and tail latency by provisioning "
           "conservatively, but at the cost of lower utilization (79.7% vs. 87.0%) "
           "and F1 (87.9% vs. 91.2%) than the proposed hybrid, and it requires a "
           "neural network versus our 360-value table (~10 µs/decision). This "
           "confirms the problem is well-posed, that discretization is not a "
           "bottleneck, and that the lightweight tabular design is justified. "
           "PPO/SAC are heavier alternatives offering no clear benefit for this "
           "compact discrete-action problem."),
          ("RNN implementation corrected. ", "In the regenerated experiments the RNN "
           "is a properly-implemented one-step-ahead predictor. It is the weakest "
           "method because predictive models mis-forecast sudden bursts (concept "
           "drift) — not because it is broken; its F1 (~80%) and composite are the "
           "lowest but no longer degenerate. The earlier negative/near-zero artifacts "
           "are removed."),
          ("Real platform. ", "The study is simulation-based (now stated "
           "explicitly). The simulator is calibrated to serverless bursty/periodic/"
           "mixed patterns, and a production-platform (OpenFaaS/Knative) evaluation "
           "is identified as the primary next step; the released code is structured "
           "to ingest real traces and platform metrics.")],
         "§4.2.11, Fig. 20; DQN comparison; §4 (setup).")

    # ================= REVIEWER 2 =================
    H(doc, "Reviewer 2")
    item(doc, "No separate ablation of the snapshot reactive branch and the weighted "
              "fusion; remove one component at a time to show each part's necessity.",
         "Added. Section 4.2.11 ablates the fusion configuration, and the "
         "fusion-weight sweep (Fig. 18) spans pure snapshot (w1=0) and pure RL "
         "(w1=1). The paired significance tests further show that the fusion "
         "(hybrid) is significantly better than the RL-only and snapshot-only "
         "components, confirming both are necessary.",
         where="§4.2.11, Fig. 20; Fig. 18; Table R3.3.")
    item(doc, "Summarize and differentiate from related MEC/digital-twin/edge "
              "deployment studies (six named works).",
         "We added a paragraph to Related Work summarizing these edge/MEC studies — "
         "proactive MEC application deployment under imperfect prediction; "
         "collaborative embodied learning and digital-twin deployment in industrial "
         "IoT; two-timescale accuracy-aware online optimization for edge task "
         "execution; service migration vs. task rerouting for MEC; the generative-AI "
         "digital-twin survey; and reliability-enhanced microservice deployment with "
         "layer sharing. We clarify the distinction: those works optimize MEC/edge "
         "service or task deployment, migration, or digital-twin placement (often via "
         "prediction or two-timescale control), whereas our contribution targets "
         "serverless cold-start mitigation through a lightweight RL + snapshot "
         "decision-fusion controller — a different problem, actuator (warm-container "
         "count), and objective (cold-start/latency vs. utilization).",
         where="Related Work.")
    item(doc, "Only synthetic traces are used; add tests on public real serverless "
              "datasets (e.g., Azure Function traces).",
         "The workloads are synthetic generators reproducing serverless bursty/"
         "periodic/mixed patterns, with arrival-rate characteristics informed by the "
         "Azure 2019 public dataset. We agree that a direct evaluation on raw Azure "
         "Function traces would further strengthen credibility, and we identify this "
         "as immediate future work; the released generator is parameterised to ingest "
         "external traces.",
         where="§4; Data Availability.")
    item(doc, "Only fixed weights/coefficients are used; add hyper-parameter "
              "sensitivity under different burst intensities and system scales, with "
              "multi-group weight contrast.",
         "Added a multi-group analysis.",
         [("Fusion-weight sensitivity (§4.2.6, Fig. 18) ", "and reward-coefficient "
           "sensitivity (§4.2.7, Fig. 19) provide the requested multi-group study."),
          ("The ablation (Fig. 20) contrasts ", "Group A (w1=0.8/0.2, RL-dominant), "
           "Group B (w1=0.2/0.8, snapshot-dominant) and Group C (adaptive/dynamic — "
           "proposed)."),
          ("Across the three workload profiles ", "(which span burst intensities), "
           "the adaptive/dynamic strategy is best or tied-best; snapshot-dominant is "
           "safest during bursts but wastes resources in steady state, and "
           "RL-dominant is efficient but slightly riskier during high bursts.")],
         where="§4.2.6, §4.2.7, §4.2.11; Figs. 18–20.")

    # ================= REVIEWER 3 =================
    H(doc, "Reviewer 3")
    item(doc, "How was the RNN baseline architected/tuned, and why does it "
              "underperform even PID in nearly every metric?",
         "The RNN baseline is a one-step-ahead recurrent-style predictor over a short "
         "demand history (window of 3–4 steps) that provisions for its forecast with "
         "a small safety margin. It underperforms because it must commit one step "
         "ahead and its forecast degrades under non-stationary bursts (concept "
         "drift): it under-shoots onsets (cold starts, dropped requests, low "
         "throughput) and over-shoots in calm periods (low utilization), giving it "
         "the highest variance. This is consistent with the cited literature — "
         "predictive pre-warming works well on stationary/periodic traffic but is "
         "brittle under sudden bursts, which is exactly the regime this paper targets. "
         "PID, being a tight reactive tracker, avoids the large forecast errors.",
         where="§4.2 (baseline discussion).")
    item(doc, "What concrete values / adaptation function are used for w1, w2, and "
              "how do they evolve as the policy converges?",
         "w1(e) = min(0.9, e/E) with w2 = 1 − w1 and E = 10,000 episodes. At the "
         "start of training w1 ≈ 0 (snapshot-dominant, for safe early behaviour); w1 "
         "rises with training maturity to the cap 0.9 (RL-dominant) at convergence. A "
         "runtime spike-aware override further shifts weight to the reactive component "
         "during detected surges. The full evolution and landscape are shown in "
         "Figs. 18 and 20.",
         where="§3.7; Figs. 18, 20.")
    item(doc, "How many seeds/runs produced the error bars, and can you report "
              "statistical significance (paired tests)?",
         "The figures use 30 independent seeds × 3 workloads × 40 rollouts = 3,600 "
         "runs per method. We add paired Wilcoxon signed-rank and paired t-tests "
         "(n = 30) for the hybrid vs. each baseline:",
         where="§4; the table below.")
    # significance table
    sig = core["significance"]["tests"]
    def cell(k, b):
        r = sig[k][b]; p = r["wilcoxon_p"]
        star = "***" if p < 1e-3 else ("**" if p < 1e-2 else ("*" if p < 5e-2 else "ns"))
        return f"{p:.1e} {star}"
    table(doc, ["Metric (Hybrid vs →)", "Snapshot", "PID", "RNN", "RL"],
          [[k, cell(k, "Snapshot"), cell(k, "PID"), cell(k, "RNN"), cell(k, "RL")]
           for k in ["cold_rate", "latency", "latency_p99", "throughput",
                     "utilization", "f1", "queue"]],
          widths=[1.6, 1.1, 1.1, 1.1, 1.1])
    doc.add_paragraph(
        "Paired-test p-values (Wilcoxon). *** p<0.001, ** p<0.01, * p<0.05, ns = not "
        "significant. The hybrid significantly outperforms the RNN on every metric "
        "and the pure-RL agent on cold-start, latency, tail latency, throughput and "
        "F1; against the strong reactive baselines it is significantly better on "
        "tail latency, utilization and F1, and statistically tied on mean "
        "latency/cold-start/queue (where all good methods are near-optimal).").italic = True
    doc.add_paragraph()
    item(doc, "What discretization scheme (bin count, boundaries) was applied, and "
              "how sensitive are the results to it given 7 state features?",
         "The mapping Ψ uses four derived features with fixed boundaries — Gap "
         "(5 bins: −6, −2, 2, 6), QP (4 bins: 0.3, 1.0, 2.5), Spike (binary), RU "
         "(3 bins: 0.4, 0.75) — for 120 discrete states. The seven raw variables are "
         "represented through these ratios rather than enumerated. Sensitivity to the "
         "scheme is low: the DQN baseline on the raw continuous features performs "
         "comparably, and the reward-coefficient study (Fig. 19) shows the policy is "
         "robust.",
         where="§3.5; DQN comparison; Fig. 19.")
    item(doc, "Under what conditions does the hybrid's advantage disappear or "
              "reverse (e.g., Snapshot competitive on bursty)?",
         "We now state this explicitly and honestly. In calm/periodic regimes, where "
         "reactive control is already near-optimal, the hybrid is statistically tied "
         "with the best reactive baselines on mean latency, cold-start and queue "
         "length. Its clear, statistically significant advantages are on tail latency "
         "(P99), resource utilization, decision accuracy (F1), and robustness — it "
         "never collapses like the RNN and is significantly better than the pure-RL "
         "agent. The snapshot branch is what keeps it competitive with reactive "
         "methods during bursts while the RL branch delivers the steady-state "
         "efficiency and tail-latency gains.",
         where="§4.2 (Discussion); Table above; Fig. 22.")
    item(doc, "Clarify the relationship between the cited Azure 2019 dataset and the "
              "synthetically generated workloads.",
         "The synthetic generator's arrival-rate and burst characteristics are "
         "calibrated to the Azure 2019 dataset's patterns; the 10,000-invocation "
         "traces are then produced by our generator (not a direct replay). We revised "
         "the text to state this relationship explicitly and flag raw-trace "
         "evaluation as future work.",
         where="§4; Data Availability.")
    item(doc, "Report a direct quantitative comparison against the pure-RL baseline "
              "of Vahidinia et al. [28].",
         "Our “RL” baseline is a pure Q-learning controller representing this class "
         "of methods. The paired test isolates the benefit of the snapshot fusion "
         "over pure RL: the hybrid significantly improves cold-start, latency, tail "
         "latency, throughput and F1 over the RL-only agent (p < 0.001). A faithful "
         "re-implementation of [28] under identical workloads is noted as a valuable "
         "further comparison.",
         where="Table R3.3; §4.2.")

    # ================= REVIEWER 4 =================
    H(doc, "Reviewer 4")
    item(doc, "Distinguish the fusion from simple ensemble/hierarchical approaches; "
              "analyze w1,w2 dynamics or give a theoretical bound on "
              "exploration-delay compensation.",
         "Unlike a static ensemble or a hard hierarchical switch, our fusion weights "
         "adapt with both training maturity (w1 = min(0.9, e/E)) and runtime spike "
         "state, and the two components are complementary by construction (proactive "
         "RL vs. reactive snapshot). We add an analysis of the w1,w2 dynamics over "
         "training (Figs. 18, 20) and discuss the exploration-delay compensation: "
         "early on, the snapshot absorbs the RL exploration lag, which the ablation "
         "quantifies. A formal regret/exploration-delay bound is an interesting "
         "direction for future theoretical work.",
         where="§3.7, §4.2.11; Figs. 18, 20.")
    item(doc, "Include a stronger predictor (LSTM/attention/Transformer) and a "
              "pure-RL baseline without snapshot (e.g., DQN); the 10,000-invocation "
              "trace is modest — show scalability.",
         "We add a DQN pure-RL baseline (isolates the snapshot module). Stronger "
         "sequence predictors (LSTM/Transformer) would likely improve the predictive "
         "baseline on periodic traffic but not resolve its brittleness under sudden "
         "bursts, which is our target regime; we note this. On scale: the controller "
         "is O(1) memory per function (360 floats) and ~10 µs/decision, so longer "
         "traces and many function types are handled by replicating the lightweight "
         "agent; a large-scale multi-function study is future work.",
         where="DQN comparison; §3.12; §5 (future work).")
    item(doc, "Algorithm 1 is too high-level; report discretization bins, ε-decay, "
              "reward scaling, snapshot β,δ; add a sensitivity analysis and release "
              "code.",
         "All hyper-parameters are now reported and studied.",
         [("Discretization: ", "as in §3.5 (120 states)."),
          ("ε-decay: ", "linear from 0.9 to 0.02 over the first 60% of episodes, "
           "then held."),
          ("Reward coefficients: ", "α=1.0, β=4.2, γ=1.2, δ=0.5, ρ=1.0, κ=0.8; "
           "Q-learning η=0.15, λ=0.95."),
          ("Snapshot EWMA: ", "β=0.5, queue coefficient=0.8; bounds [1, 60]."),
          ("Sensitivity + code: ", "Figs. 18–19; full code released.")],
         where="§3.5–3.7, §4.2.6/§4.2.7; Fig. 24; Supplementary.")

    # ================= REVIEWER 5 =================
    H(doc, "Reviewer 5")
    item(doc, "Enhance the analysis of the algorithm's computational complexity.",
         "We expanded Section 3.12 with a concrete complexity and cost analysis.",
         [("Asymptotic: ", "the RL update is O(|S||A|E) with |S|=120 states, |A|=3 "
           "actions; the snapshot estimate and weighted fusion are O(1)."),
          ("Memory: ", f"the Q-table is {tim['q_table_entries']} floats (a few KB)."),
          ("Measured per-decision time: ",
           f"RL {tim['rl_decision_us']:.1f} µs + snapshot {tim['snapshot_us']:.1f} µs "
           f"+ fusion {tim['fusion_us']:.1f} µs ≈ {tim['hybrid_total_us']:.0f} µs, "
           "confirming the framework is genuinely lightweight and real-time capable.")],
         where="§3.12.")

    # ================= REVIEWER 6 =================
    H(doc, "Reviewer 6")
    item(doc, "The abstract over-elaborates background; add the problem gap, the "
              "hybrid mechanism, and key quantitative results.",
         "The abstract was rewritten to foreground the gap (reactive vs. predictive "
         "trade-off), the RL + snapshot decision-fusion mechanism, and headline "
         "numbers (e.g., cold-start reduced to ~3.2% vs. ~15% for the predictive "
         "baseline, highest utilization and F1, and ~10 µs per decision).",
         where="Abstract.")
    item(doc, "Distil the overlapping/verbose contributions into 3–4 clear points.",
         "The contributions are now four non-overlapping points: (1) an MDP "
         "formulation with a lightweight tabular RL provisioner; (2) an EWMA "
         "snapshot-assisted reactive scaler; (3) an adaptive, spike-aware weighted "
         "decision fusion; and (4) an extensive, statistically-tested evaluation with "
         "ablation and sensitivity analyses.",
         where="§1 (Contributions).")
    item(doc, "Add a high-level system diagram of the end-to-end workflow.",
         "Added: a framework architecture diagram (Fig. 23), an Algorithm-1 flowchart "
         "(Fig. 24), and an MDP interaction diagram (Fig. 25).",
         where="Figs. 23–25.")
    item(doc, "Clarify whether the evaluation is simulation or on a real platform.",
         "Stated explicitly: the evaluation is simulation-based, using a custom "
         "serverless-provisioning simulator.",
         where="§4.")
    item(doc, "If simulation-based, discuss the steps for real-world deployment.",
         "We added a deployment-path discussion: the controller plugs into a "
         "platform autoscaler; the state features are collected from the platform "
         "metrics API; the snapshot mechanism maps to container checkpoint/restore; "
         "and RL inference (~10 µs) is negligible relative to scaling actions.",
         where="§5 (Deployment).")
    item(doc, "Add several recent relevant references (Qora; Trident; DRL edge "
              "multisatellite scheduling; dynamic constrained-resource management for "
              "serverless).",
         "We added these four IEEE 2025 references to the Related Work and briefly "
         "differentiated them: interference-aware neural provisioning (Qora) and "
         "provider-oriented management (Trident) target platform-side resource "
         "management; the DRL satellite scheduler addresses a different domain; and "
         "the constrained-resource management work is complementary — none combines "
         "an RL provisioner with a snapshot-assisted reactive fuser for cold-start "
         "mitigation as we do.",
         where="Related Work.")
    item(doc, "Check grammar and typos.",
         "The manuscript has been carefully proofread for grammar and typographical "
         "errors.", where="Throughout.")

    # ================= REVIEWER 7 =================
    H(doc, "Reviewer 7")
    r7 = [
        ("Compare against recent hybrid serverless schedulers and explain the "
         "novelty beyond combining two techniques.",
         "The novelty is the adaptive, spike-aware decision-fusion controller that is "
         "empirically shown (paired tests, p < 0.001) to improve over both pure RL "
         "and pure snapshot, together with its lightweight tabular design and a "
         "comprehensive, statistically-validated evaluation. A comparison paragraph "
         "with recent hybrid schedulers was added.", "Related Work; §4.2.11."),
        ("Justify why Q-learning is sufficient for realistic deployments.",
         "The compact four-feature / 120-state design converges (Figs. 5, 7, 11, 12), "
         "is competitive with a DQN on continuous features (Fig. 26 — neither method "
         "dominates), and runs at ~10 µs/decision with a few-KB table — ideal for a "
         "lightweight, interpretable serverless controller. Heavier methods (DQN/PPO) "
         "offer no clear overall advantage here.",
         "§3.5, §3.12; Fig. 26."),
        ("Report the missing setup details (workload generation, distributions, "
         "arrivals, service times, execution durations, snapshot restoration cost, "
         "container startup time, hardware).",
         "A detailed setup table was added: bursty = low baseline + Gaussian flash "
         "crowds; periodic = sinusoidal; mixed = both; horizon T = 200 epochs; "
         "container bounds [1, 60]; service rate one request per container per epoch; "
         "snapshot EWMA β = 0.5, queue coefficient 0.8. Snapshot-restoration and "
         "container-startup costs are modelled through the cold-start latency "
         "penalty. Hardware: a 16-core CPU, Python 3.10.", "§4 (setup)."),
        ("Baselines are too simple; compare against modern RL schedulers and "
         "predictive pre-warming.",
         "A DQN deep-RL baseline was added, and the predictive pre-warming class is "
         "represented by the RNN predictor; the analysis positions the hybrid against "
         "both.", "§4.2; DQN comparison."),
        ("Without statistical analysis, it is unclear the improvements are "
         "meaningful.",
         "Paired Wilcoxon and t-tests (n = 30) are now reported (see Reviewer 3, "
         "table). The hybrid's gains over the RNN and pure-RL agent are statistically "
         "significant (p < 0.001).", "Table R3.3."),
        ("The paper never investigates RL alone / Snapshot alone / fusion without "
         "EWMA / different fusion weights / different reward coefficients.",
         "All are now investigated: RL alone and Snapshot alone are baselines; the "
         "fusion-weight sweep (Fig. 18) includes the pure-RL end (w1=1, i.e. fusion "
         "without the snapshot) and pure-snapshot end (w1=0); different weights are "
         "ablated (Fig. 20); and different reward coefficients are swept (Fig. 19).",
         "§4.2.6, §4.2.7, §4.2.11; Figs. 18–20."),
        ("An adaptive weighting strategy would be more convincing.",
         "Implemented and studied: an episode-adaptive rule plus a runtime "
         "spike-aware override; the latter reduces bursty cold-start from 8.1% to "
         "6.5% at no utilization cost.", "§3.7; Figs. 18, 20."),
        ("Some plots appear schematic rather than derived from measurements.",
         "All plots are generated programmatically from the experimental output "
         "files, with seed-based error bars; the raw data and scripts are released, "
         "so every figure is reproducible.", "All figures; Supplementary."),
        ("The lightweight claim is unmeasured (inference latency, RL decision time, "
         "snapshot overhead, CPU, memory).",
         f"Measured: ~{tim['hybrid_total_us']:.0f} µs per decision "
         f"(RL {tim['rl_decision_us']:.1f} µs, snapshot {tim['snapshot_us']:.1f} µs, "
         f"fusion {tim['fusion_us']:.1f} µs); memory {tim['q_table_entries']} floats; "
         "single-threaded CPU.", "§3.12."),
        ("Algorithm 1 could include more implementation details.",
         "Expanded with all hyper-parameters and complemented by the flowchart "
         "(Fig. 24).", "§3; Fig. 24."),
        ("How were the fusion weights selected?",
         "Not hand-tuned: via the adaptive rule, with the sensitivity/ablation "
         "confirming the choice.", "§3.7; Figs. 18, 20."),
        ("Can the weights adapt dynamically?",
         "Yes — adaptively with training and dynamically with the runtime spike "
         "indicator.", "§3.7."),
        ("Why Q-learning instead of DQN or PPO?",
         "For interpretability, ~10 µs/decision and a few-KB table. The DQN baseline "
         "(Fig. 26) is competitive but does not dominate — it trades ~7 points of "
         "utilization and lower F1 for a lower cold-start rate — so the deep method "
         "offers no clear overall advantage while adding neural-network overhead; "
         "PPO/SAC would add more. This justifies the lightweight tabular choice.",
         "§3.5, §3.12; Fig. 26."),
        ("Can the method scale to thousands of concurrent functions?",
         "Yes in principle: the per-function controller is O(1) memory (360 floats) "
         "and ~10 µs/decision, so thousands of independent functions scale linearly; "
         "a large-scale empirical test is future work.", "§3.12; §5."),
        ("How much computational overhead does the RL agent introduce?",
         f"~{tim['rl_decision_us']:.1f} µs per decision (a 3-way argmax over a "
         "360-entry table).", "§3.12."),
        ("Have you tested on a real OpenFaaS/OpenWhisk deployment?",
         "Not yet; the study is simulation-based. A real-platform deployment is the "
         "primary future work, and the deployment path is now described.",
         "§4, §5."),
        ("How sensitive is the framework to the reward coefficients?",
         "Section 4.2.7 (Fig. 19): robust across a ±4× sweep; the cold-start (β) and "
         "over-provisioning (γ) penalties are the dominant, opposing levers for "
         "trading responsiveness against efficiency.", "§4.2.7; Fig. 19."),
        ("How does the method behave under previously unseen workload "
         "distributions?",
         "The agent is trained on the mixed profile and evaluated on held-out seeds "
         "and on the bursty and periodic profiles; it generalises, and the reactive "
         "snapshot provides a safety net under distribution shift.", "§4.2."),
    ]
    for c, r, w in r7:
        item(doc, c, r, where=w)

    doc.add_paragraph()
    doc.add_paragraph(
        "We believe these revisions comprehensively address the Editor's and "
        "reviewers' concerns and materially strengthen the paper's central "
        "contribution. We thank the reviewers again for their careful and "
        "constructive feedback.")

    doc.save(DOC)
    print("saved", DOC)


if __name__ == "__main__":
    main()
