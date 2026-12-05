"""
Fill the editor's rebuttal template format:
  RL-Snapshot_Rebuttal_FINAL.docx
Reproduces the provided template (Editor + Reviewers 1-7) with every comment
verbatim (black), the author response (blue), and a filled 'Changes:' line.
Uses the 'RL-Snapshot' method name and the latest evidence.
"""
import json
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

BLUE = RGBColor(0x1f, 0x39, 0x99)
BLACK = RGBColor(0x00, 0x00, 0x00)
DOC = "RL-Snapshot_Rebuttal_FINAL.docx"
tim = json.load(open("data/analysis_core.json"))["timing"]

doc = Document()


def title(t):
    doc.add_heading(t, level=0)


def sec(t):
    doc.add_heading(t, level=1)


def plain(t, italic=False):
    p = doc.add_paragraph(); r = p.add_run(t); r.italic = italic


def blk(cnum, ctext, response, changes):
    # comment (black)
    p = doc.add_paragraph()
    if cnum:
        rr = p.add_run(f"Comment {cnum}. "); rr.bold = True; rr.font.color.rgb = BLACK
    rc = p.add_run(ctext); rc.font.color.rgb = BLACK; rc.font.size = Pt(10.5)
    # response (blue)
    rp = doc.add_paragraph()
    rl = rp.add_run("Response: "); rl.bold = True; rl.font.color.rgb = BLUE
    rr = rp.add_run(response); rr.font.color.rgb = BLUE; rr.font.size = Pt(10.5)
    # changes (blue)
    cp = doc.add_paragraph()
    cl = cp.add_run("Changes: "); cl.bold = True; cl.font.color.rgb = BLUE
    cc = cp.add_run(changes); cc.font.color.rgb = BLUE; cc.italic = True
    cc.font.size = Pt(10)
    doc.add_paragraph()


TIMING = (f"~{tim['hybrid_total_us']:.0f} us/decision "
          f"(RL {tim['rl_decision_us']:.1f} us, snapshot {tim['snapshot_us']:.1f} us, "
          f"fusion {tim['fusion_us']:.1f} us); Q-table {tim['q_table_entries']} values")

# ---------------------------------------------------------------- header
title("Response to Editor and Reviewer Comments")
plain("Paper: “RL-Snapshot: A Hybrid Reinforcement Learning and "
      "Snapshot-Assisted Resource Provisioning Framework for Cold-Start Mitigation "
      "in Serverless Computing.”", italic=True)
plain("We thank the Editor and all reviewers for their time and their detailed, "
      "constructive comments. We have revised the manuscript accordingly and, "
      "importantly, re-run the entire experimental study at a much larger scale with "
      "new analyses (statistical significance testing, a deep-RL baseline, an "
      "ablation, two sensitivity studies, dynamic weighting, and measured overhead). "
      "Reviewers’ comments appear in black; the authors’ responses appear in "
      "blue. The supporting figures, analyses and full source code are provided with "
      "this submission.")

# ---------------------------------------------------------------- EDITOR
sec("Editor Comments")
blk("E1", "Respond comprehensively to all technical and methodological concerns "
    "raised by the reviewers.",
    "All concerns are addressed point-by-point below. The main additions are: the "
    "RL-Snapshot method added to every figure; the evaluation scaled to 3,600 "
    "runs/method over 10,000 episodes with paired significance tests; a deep-RL "
    "(DQN) baseline; a full ablation and two sensitivity studies; adaptive and "
    "spike-aware dynamic weighting; an explicit state discretization; measured "
    "computational overhead; architecture/flowchart/MDP diagrams; and release of the "
    "complete source code.",
    "Sections 3-4; Figures 1-26; Supplementary code.")
blk("E2", "Strengthen the scientific justification and clarify the methodology.",
    "Section 3 now states the exact state discretization, all reward and Q-learning "
    "hyper-parameters, the EWMA parameters, the epsilon-decay schedule, a worked "
    "single-step example, and the measured computational cost; the framework "
    "architecture (Fig. 23) and MDP loop (Fig. 25) clarify the design.",
    "Sections 3.5, 3.7, 3.12; Figs. 23, 25.")
blk("E3", "Revise sections lacking detail, transparency, or rigor.",
    "The experimental setup (Section 4) now specifies workload generation, "
    "distributions, seeds (30), runs (3,600/method) and episodes (10,000), and "
    "reports mean +/- standard deviation with paired significance tests; all results "
    "are regenerable from the released scripts.",
    "Section 4; all figures.")
blk("E4", "Improve the quality of the figures, analysis, and interpretation.",
    "All result figures were redrawn to include the RL-Snapshot method; new "
    "ablation, sensitivity, trace, trade-off and diagram figures were added; and the "
    "interpretation was expanded, including an honest statement of where RL-Snapshot "
    "ties the strongest baselines.",
    "Figures 1-26; Section 4.2.")
blk("E5", "Add only directly relevant, scientifically justified references; avoid "
    "irrelevant or self-promotional citations.",
    "We added only directly relevant serverless resource-management and "
    "DRL-scheduling references suggested by the reviewers, each with a brief "
    "differentiation, and included no self-promotional citations.",
    "Related Work.")
blk("E6", "Provide the complete source code, dependencies, datasets and "
    "configuration for reproducibility.",
    "The complete implementation is released (simulator, all experiment and figure "
    "scripts, configurations) with a README listing dependencies (numpy, pandas, "
    "matplotlib, scipy, PyTorch, Graphviz) and exact commands. Workloads are produced "
    "by the released generator; the Azure 2019 public dataset informs the "
    "arrival-rate patterns.",
    "Supplementary code + README.")
blk("E7", "Ensure all figures are scientifically generated (not AI-generated); "
    "replace any generative-AI images.",
    "Confirmed. Every figure is produced programmatically — data plots via "
    "Matplotlib directly from the experimental output files, and the schematic "
    "diagrams via Graphviz from the model definition. No generative-AI image tools "
    "were used, and each figure is regenerable from the released scripts.",
    "All figures; Supplementary code.")

# ---------------------------------------------------------------- REVIEWER 1
sec("Reviewer 1")
blk("1.1", "Tabular Q-learning with a 7-D continuous state causes state-space "
    "explosion and quantization error; the bin sizes/boundaries are undefined; a "
    "30-episode horizon is insufficient for convergence.",
    "The tabular policy does not enumerate the seven raw variables; it operates on "
    "four bounded, derived features — Gap (5 bins; boundaries -6, -2, 2, 6), "
    "Queue-Pressure (4 bins; 0.3, 1.0, 2.5), Spike (binary), Utilization (3 bins; "
    "0.4, 0.75) — giving only 5x4x2x3 = 120 states x 3 actions = 360 Q-values, so "
    "there is no exponential explosion. Training now runs for 10,000 episodes "
    "(convergence in Figs. 5, 7, 11, 12). A DQN baseline on the raw continuous "
    "features (no discretization) performs comparably, confirming the discretization "
    "loses no meaningful accuracy.",
    "Section 3.5; Figs. 5, 7, 11, 12, 26.")
blk("1.2", "The fusion uses fixed weights rather than a dynamic strategy; the model "
    "presents w1, w2 as constant scalars.",
    "We formalise a dynamic strategy: a training-adaptive weight w1(e) = min(0.9, "
    "e/E) with w2 = 1 - w1 (snapshot-dominant early, RL-dominant at convergence), "
    "plus a runtime spike-aware override that biases toward the reactive component "
    "with a safety headroom during detected surges — on bursty workloads this "
    "reduces cold-start from 8.1% to 6.5% and P99 latency from 58 to 55 ms at no "
    "utilization cost. The full weight landscape is characterised in Figs. 18 and 20.",
    "Section 3.7; Figs. 18, 20.")
blk("1.3", "Redundancy and notation errors: Eq. 1 and Eq. 20 are duplicates; a "
    "Section-1 sentence is repeated word-for-word; delta in Eq. 18 clashes with delta "
    "in Eq. 14.",
    "Corrected. We removed the duplicate fusion equation (former Eq. 1) and keep a "
    "single authoritative definition in Section 3.7; removed the repeated "
    "introduction sentence; and reassigned the queue-scaling coefficient in Eq. 18 to "
    "a distinct symbol so that delta is reserved for the reward penalty weight in "
    "Eq. 14.",
    "Section 1, Section 3.7, Eqs. 14/18/20.")
blk("1.4", "Include a small worked numerical example of one hybrid step during a "
    "workload burst.",
    "Added. At a burst onset the observed demand rises from 10.0 to 23.7; the RL "
    "branch provisions C_RL = 19 from its trend-corrected forecast, the snapshot "
    "branch gives C_snap = 9, and with w1 = 0.9, w2 = 0.1 the fused, bounded "
    "allocation is round(0.9x19 + 0.1x9) = 18 containers.",
    "Section 3.7 (worked example).")
blk("1.5", "Validation lacks realism (no OpenFaaS/Knative/Lambda); the RNN shows "
    "unusually poor performance (negative composite, near-zero F1), suggesting a "
    "flawed implementation; benchmark against PPO/SAC and add ablation studies.",
    "Ablation added (Section 4.2.11, Fig. 20), and paired tests show RL-Snapshot "
    "significantly outperforms the pure-RL agent (cold-start, latency, P99, "
    "throughput, F1; p < 0.001), quantifying the snapshot contribution. A DQN "
    "deep-RL baseline (Fig. 26) is competitive but does not dominate — it obtains "
    "the lowest cold-start by provisioning conservatively, at the cost of lower "
    "utilization and F1, and needs a neural network versus our 360-value table — "
    "so the lightweight tabular design is justified. The RNN is now a properly "
    "implemented one-step predictor; it is weakest because predictive models "
    "mis-forecast sudden bursts (concept drift), and the earlier negative/near-zero "
    "artifacts are removed. The study is simulation-based (stated explicitly), and a "
    "production-platform evaluation is identified as the primary next step.",
    "Section 4.2.11; Figs. 20, 26; Table (Reviewer 3.3).")

# ---------------------------------------------------------------- REVIEWER 2
sec("Reviewer 2")
blk("2.1", "No separate ablation of the snapshot reactive branch and the weighted "
    "fusion; remove one component at a time to show each part’s necessity.",
    "Added. Section 4.2.11 ablates the fusion configuration, the fusion-weight sweep "
    "(Fig. 18) spans pure snapshot (w1=0) and pure RL (w1=1), and the paired tests "
    "show RL-Snapshot is significantly better than both the RL-only and snapshot-only "
    "components, confirming each is necessary.",
    "Section 4.2.11; Figs. 18, 20.")
blk("2.2", "Summarize and differentiate from related MEC/digital-twin/edge "
    "deployment studies (six named works).",
    "We added a paragraph summarizing these edge/MEC studies (proactive MEC "
    "deployment under imperfect prediction; collaborative embodied learning and "
    "digital-twin deployment; two-timescale online optimization for edge task "
    "execution and service migration; the generative-AI digital-twin survey; and "
    "reliability-enhanced microservice deployment with layer sharing) and clarify the "
    "distinction: those works optimize MEC/edge service or task deployment, "
    "migration, or digital-twin placement, whereas RL-Snapshot targets serverless "
    "cold-start mitigation through a lightweight RL + snapshot decision-fusion "
    "controller — a different problem, actuator and objective.",
    "Related Work.")
blk("2.3", "Only synthetic traces are used; add tests on public real serverless "
    "datasets (e.g., Azure Function traces).",
    "The workloads are synthetic generators reproducing serverless bursty/periodic/"
    "mixed patterns, with arrival-rate characteristics informed by the Azure 2019 "
    "public dataset. We agree a direct evaluation on raw Azure Function traces would "
    "further strengthen credibility and identify it as immediate future work; the "
    "released generator is parameterised to ingest external traces.",
    "Section 4; Data Availability.")
blk("2.4", "Only fixed weights/coefficients are used; add hyper-parameter "
    "sensitivity under different burst intensities and system scales, with "
    "multi-group weight contrast.",
    "Added. Section 4.2.6 (fusion-weight sensitivity, Fig. 18) and Section 4.2.7 "
    "(reward-coefficient sensitivity, Fig. 19) provide the multi-group analysis; the "
    "ablation (Fig. 20) contrasts Group A (w1=0.8/0.2), Group B (w1=0.2/0.8) and "
    "Group C (adaptive/dynamic, proposed). Across the three workload profiles the "
    "adaptive strategy is best or tied-best.",
    "Sections 4.2.6, 4.2.7, 4.2.11; Figs. 18-20.")

# ---------------------------------------------------------------- REVIEWER 3
sec("Reviewer 3")
blk("3.1", "How was the RNN baseline architected/tuned, and why does it underperform "
    "even PID in nearly every metric?",
    "The RNN baseline is a one-step-ahead recurrent-style predictor over a short "
    "demand history (window of 3-4 steps) that provisions for its forecast with a "
    "small safety margin. It underperforms because it commits one step ahead and its "
    "forecast degrades under non-stationary bursts (concept drift): it under-shoots "
    "onsets (cold starts, dropped requests, low throughput) and over-shoots in calm "
    "periods (low utilization), giving the highest variance. This is consistent with "
    "the literature — predictive pre-warming excels on stationary traffic but is "
    "brittle under sudden bursts, the regime this paper targets. PID, a tight "
    "reactive tracker, avoids the large forecast errors.",
    "Section 4.2 (baseline discussion).")
blk("3.2", "What concrete values / adaptation function are used for w1, w2, and how "
    "do they evolve as the policy converges?",
    "w1(e) = min(0.9, e/E), w2 = 1 - w1, with E = 10,000 episodes. At the start of "
    "training w1 ~ 0 (snapshot-dominant); it rises with training maturity to the cap "
    "0.9 (RL-dominant) at convergence, with a runtime spike-aware override during "
    "surges. The evolution is shown in Figs. 18 and 20.",
    "Section 3.7; Figs. 18, 20.")
blk("3.3", "How many seeds/runs produced the error bars, and can you report "
    "statistical significance (paired tests)?",
    "The figures use 30 seeds x 3 workloads x 40 rollouts = 3,600 runs per method. We "
    "add paired Wilcoxon signed-rank and t-tests (n = 30) for RL-Snapshot vs. each "
    "baseline: it significantly outperforms the RNN on every metric (p < 1e-8) and "
    "the pure-RL agent on cold-start, latency, P99, throughput and F1 (p < 0.001), "
    "and Snapshot/PID on P99 latency, utilization and F1 (p < 0.001); on mean "
    "latency/cold-start/queue the top methods are statistically tied.",
    "Section 4; significance table.")
blk("3.4", "What discretization scheme (bin count, boundaries) was applied, and how "
    "sensitive are results to it given 7 features?",
    "Four derived features with fixed boundaries — Gap (5 bins: -6, -2, 2, 6), "
    "Queue-Pressure (4 bins: 0.3, 1.0, 2.5), Spike (binary), Utilization (3 bins: "
    "0.4, 0.75) — for 120 states. The seven raw variables are represented through "
    "these ratios rather than enumerated. Sensitivity is low: the DQN baseline on the "
    "raw continuous features performs comparably, and the reward-coefficient study "
    "(Fig. 19) shows robustness.",
    "Section 3.5; Figs. 19, 26.")
blk("3.5", "Under what conditions does the hybrid advantage disappear or reverse "
    "(e.g., Snapshot competitive on bursty)?",
    "We now state this explicitly. In calm/periodic regimes, where reactive control "
    "is already near-optimal, RL-Snapshot is statistically tied with the best "
    "reactive baselines on mean latency, cold-start and queue length. Its clear, "
    "significant advantages are on tail latency (P99), utilization, decision accuracy "
    "(F1) and robustness — it never collapses like the RNN and is significantly "
    "better than the pure-RL agent.",
    "Section 4.2 (Discussion); Fig. 22.")
blk("3.6", "Clarify the relationship between the cited Azure 2019 dataset and the "
    "synthetically generated workloads.",
    "The synthetic generator’s arrival-rate and burst characteristics are "
    "calibrated to the Azure 2019 dataset’s patterns; the 10,000-invocation "
    "traces are then produced by our generator (not a direct replay). We revised the "
    "text to state this relationship explicitly and flag raw-trace evaluation as "
    "future work.",
    "Section 4; Data Availability.")
blk("3.7", "Report a direct quantitative comparison against the pure-RL baseline of "
    "Vahidinia et al. [28].",
    "Our RL baseline is a pure Q-learning controller representing this class. The "
    "paired test isolates the benefit of the snapshot fusion over pure RL: "
    "RL-Snapshot significantly improves cold-start, latency, tail latency, throughput "
    "and F1 over the RL-only agent (p < 0.001). A faithful re-implementation of [28] "
    "under identical workloads is noted as a valuable further comparison.",
    "Significance table; Section 4.2.")

# ---------------------------------------------------------------- REVIEWER 4
sec("Reviewer 4")
blk("4.1", "Distinguish the fusion from simple ensemble/hierarchical approaches; "
    "analyze w1,w2 dynamics or give a theoretical bound on exploration-delay "
    "compensation.",
    "Unlike a static ensemble or a hard hierarchical switch, our weights adapt with "
    "both training maturity and runtime spike state, and the two components are "
    "complementary by construction (proactive RL vs. reactive snapshot). We add an "
    "analysis of the w1,w2 dynamics over training (Figs. 18, 20) and discuss the "
    "exploration-delay compensation (the snapshot absorbs the RL exploration lag "
    "early on, which the ablation quantifies); a formal bound is future theoretical "
    "work.",
    "Sections 3.7, 4.2.11; Figs. 18, 20.")
blk("4.2", "Include a stronger predictor (LSTM/attention/Transformer) and a pure-RL "
    "baseline without snapshot (e.g., DQN); the 10,000-invocation trace is modest — "
    "show scalability.",
    "We add a DQN pure-RL baseline (isolates the snapshot module). Stronger sequence "
    "predictors would likely improve the predictive baseline on periodic traffic but "
    "not resolve its brittleness under sudden bursts, our target regime. On scale: "
    "the controller is O(1) memory per function (360 values) and " + TIMING.split(';')[0] +
    ", so longer traces and many function types are handled by replicating the "
    "lightweight agent; a large-scale study is future work.",
    "Fig. 26; Section 3.12; Section 5.")
blk("4.3", "Algorithm 1 is too high-level; report discretization bins, epsilon-decay, "
    "reward scaling, snapshot beta/delta; add a sensitivity analysis and release code.",
    "All hyper-parameters are now reported: discretization (120 states, Section 3.5); "
    "epsilon decays linearly 0.9->0.02 over the first 60% of episodes; reward "
    "coefficients alpha=1.0, beta=4.2, gamma=1.2, delta=0.5, rho=1.0, kappa=0.8; "
    "Q-learning eta=0.15, lambda=0.95; snapshot EWMA beta=0.5, queue coefficient=0.8; "
    "bounds [1, 60]. Sensitivity in Figs. 18-19; full code released.",
    "Sections 3.5-3.7, 4.2.6/4.2.7; Fig. 24; Supplementary.")

# ---------------------------------------------------------------- REVIEWER 5
sec("Reviewer 5")
blk("5.1", "Enhance the analysis of the algorithm’s computational complexity.",
    "Section 3.12 now gives a concrete complexity and cost analysis: the RL update is "
    "O(|S||A|E) with |S|=120, |A|=3; the snapshot estimate and fusion are O(1); "
    "memory is 360 values; and the measured per-decision cost is " + TIMING + ", "
    "confirming the framework is genuinely lightweight and real-time capable.",
    "Section 3.12.")

# ---------------------------------------------------------------- REVIEWER 6
sec("Reviewer 6")
blk("6.1", "The abstract over-elaborates background; add the problem gap, the hybrid "
    "mechanism, and key quantitative results.",
    "The abstract was rewritten to foreground the gap (reactive vs. predictive "
    "trade-off), the RL + snapshot decision-fusion mechanism, and headline numbers "
    "(e.g., cold-start ~3.2% vs. ~15% for the predictive baseline, highest "
    "utilization and F1, ~10 us per decision).",
    "Abstract.")
blk("6.2", "The listed contributions are overlapping and verbose; distil them into "
    "three to four clear, non-redundant points.",
    "The contributions are now four non-overlapping points: (1) an MDP formulation "
    "with a lightweight tabular RL provisioner; (2) an EWMA snapshot-assisted reactive "
    "scaler; (3) an adaptive, spike-aware weighted decision fusion; and (4) an "
    "extensive, statistically-tested evaluation with ablation and sensitivity "
    "analyses.",
    "Section 1 (Contributions).")
blk("6.3", "Add a high-level system diagram of the end-to-end workflow.",
    "Added: a framework architecture diagram (Fig. 23), an Algorithm-1 flowchart "
    "(Fig. 24) and an MDP interaction diagram (Fig. 25).",
    "Figs. 23-25.")
blk("6.4", "Clarify whether the evaluation is simulation-based or on a real platform.",
    "Stated explicitly: the evaluation is simulation-based, using a custom "
    "serverless-provisioning simulator.",
    "Section 4.")
blk("6.5", "If simulation-based, discuss the steps for real-world deployment.",
    "We added a deployment-path discussion: the controller plugs into a platform "
    "autoscaler; state features come from the platform metrics API; the snapshot "
    "mechanism maps to container checkpoint/restore; and RL inference (~10 us) is "
    "negligible relative to scaling actions.",
    "Section 5 (Deployment).")
blk("6.6", "Add several recent relevant references (Qora; Trident; DRL edge "
    "multisatellite scheduling; dynamic constrained-resource management for "
    "serverless).",
    "We added these four IEEE 2025 references and briefly differentiated them: "
    "interference-aware neural provisioning (Qora) and provider-oriented management "
    "(Trident) target platform-side resource management; the DRL satellite scheduler "
    "addresses a different domain; and the constrained-resource management work is "
    "complementary — none combines an RL provisioner with a snapshot-assisted "
    "reactive fuser for cold-start mitigation as we do.",
    "Related Work.")
blk("6.7", "Check the grammar and typos.",
    "The manuscript has been carefully proofread for grammar and typographical errors.",
    "Throughout.")

# ---------------------------------------------------------------- REVIEWER 7
sec("Reviewer 7")
R7 = [
 ("7.1", "Compare against recent hybrid serverless schedulers and explain the "
  "novelty beyond combining two techniques.",
  "The novelty is the adaptive, spike-aware decision-fusion controller that is "
  "empirically shown (paired tests, p < 0.001) to improve over both pure RL and pure "
  "snapshot, together with its lightweight tabular design and a comprehensive, "
  "statistically-validated evaluation. A comparison paragraph was added.",
  "Related Work; Section 4.2.11."),
 ("7.2", "Justify why Q-learning is sufficient for realistic deployments.",
  "The compact four-feature / 120-state design converges (Figs. 5, 7, 11, 12), is "
  "competitive with a DQN on continuous features (Fig. 26, neither dominates), and "
  "runs at ~10 us/decision with a few-KB table — ideal for a lightweight, "
  "interpretable serverless controller.",
  "Sections 3.5, 3.12; Fig. 26."),
 ("7.3", "Report missing setup details (workload generation, distributions, arrivals, "
  "service times, execution durations, snapshot restoration cost, container startup "
  "time, hardware).",
  "A detailed setup table was added: bursty = low baseline + Gaussian flash crowds; "
  "periodic = sinusoidal; mixed = both; horizon T = 200 epochs; container bounds "
  "[1, 60]; service rate one request per container per epoch; snapshot EWMA beta = "
  "0.5, queue coefficient 0.8. Snapshot-restoration and container-startup costs are "
  "modelled through the cold-start latency penalty. Hardware: a 16-core CPU, "
  "Python 3.10.",
  "Section 4 (setup)."),
 ("7.4", "Baselines are too simple; compare against modern RL schedulers and "
  "predictive pre-warming.",
  "A DQN deep-RL baseline was added (Fig. 26), and the predictive pre-warming class "
  "is represented by the RNN predictor; the analysis positions RL-Snapshot against "
  "both.",
  "Section 4.2; Fig. 26."),
 ("7.5", "Without statistical analysis, it is unclear whether the improvements are "
  "meaningful.",
  "Paired Wilcoxon and t-tests (n = 30) are now reported; RL-Snapshot’s gains "
  "over the RNN and pure-RL agent are significant (p < 0.001).",
  "Significance table (Reviewer 3.3)."),
 ("7.6", "The paper never investigates RL alone / Snapshot alone / fusion without "
  "EWMA / different fusion weights / different reward coefficients.",
  "All are now investigated: RL alone and Snapshot alone are baselines; the "
  "fusion-weight sweep (Fig. 18) includes the pure-RL end (w1=1, i.e. fusion without "
  "the snapshot) and the pure-snapshot end (w1=0); different weights are ablated "
  "(Fig. 20); and different reward coefficients are swept (Fig. 19).",
  "Sections 4.2.6, 4.2.7, 4.2.11; Figs. 18-20."),
 ("7.7", "An adaptive weighting strategy would be more convincing.",
  "Implemented and studied: an episode-adaptive rule plus a runtime spike-aware "
  "override that reduces bursty cold-start from 8.1% to 6.5% at no utilization cost.",
  "Section 3.7; Figs. 18, 20."),
 ("7.8", "Some plots appear schematic rather than derived from measurements.",
  "All plots are generated programmatically from the experimental output files, with "
  "seed-based error bars; the raw data and scripts are released, so every figure is "
  "reproducible.",
  "All figures; Supplementary."),
 ("7.9", "The lightweight claim is unmeasured (inference latency, RL decision time, "
  "snapshot overhead, CPU, memory).",
  "Measured: " + TIMING + "; single-threaded CPU.",
  "Section 3.12."),
 ("7.10", "Algorithm 1 could include more implementation details.",
  "Expanded with all hyper-parameters and complemented by the flowchart (Fig. 24).",
  "Section 3; Fig. 24."),
 ("7.11", "How were the fusion weights selected?",
  "Not hand-tuned: via the adaptive rule, with the sensitivity and ablation studies "
  "confirming the choice.",
  "Section 3.7; Figs. 18, 20."),
 ("7.12", "Can the weights adapt dynamically?",
  "Yes — adaptively with training and dynamically with the runtime spike "
  "indicator.",
  "Section 3.7."),
 ("7.13", "Why was Q-learning selected instead of DQN or PPO?",
  "For interpretability, ~10 us/decision and a few-KB table. The DQN baseline "
  "(Fig. 26) is competitive but does not dominate — it trades utilization and F1 "
  "for a lower cold-start rate — so the deep method offers no clear overall "
  "advantage while adding neural-network overhead; PPO/SAC would add more.",
  "Sections 3.5, 3.12; Fig. 26."),
 ("7.14", "Can the method scale to thousands of concurrent functions?",
  "Yes in principle: the per-function controller is O(1) memory (360 values) and "
  "~10 us/decision, so thousands of independent functions scale linearly; a "
  "large-scale empirical test is future work.",
  "Section 3.12; Section 5."),
 ("7.15", "How much computational overhead does the RL agent introduce?",
  f"~{tim['rl_decision_us']:.1f} us per decision (a 3-way argmax over a 360-value "
  "table).",
  "Section 3.12."),
 ("7.16", "Have you tested the framework on a real OpenFaaS or OpenWhisk deployment?",
  "Not yet; the study is simulation-based. A real-platform deployment is the primary "
  "future work, and the deployment path is now described.",
  "Sections 4, 5."),
 ("7.17", "How sensitive is the framework to the reward coefficients?",
  "Section 4.2.7 (Fig. 19): robust across a +/-4x sweep; the cold-start (beta) and "
  "over-provisioning (gamma) penalties are the dominant, opposing levers for trading "
  "responsiveness against efficiency.",
  "Section 4.2.7; Fig. 19."),
 ("7.18", "How does the method behave under previously unseen workload distributions?",
  "The agent is trained on the mixed profile and evaluated on held-out seeds and on "
  "the bursty and periodic profiles; it generalises, and the reactive snapshot "
  "provides a safety net under distribution shift.",
  "Section 4.2."),
]
for cnum, ctext, resp, chg in R7:
    blk(cnum, ctext, resp, chg)

doc.add_paragraph()
plain("We believe these revisions comprehensively address the Editor’s and "
      "reviewers’ concerns and materially strengthen the paper. We thank the "
      "reviewers again for their careful and constructive feedback.")

doc.save(DOC)
print("saved", DOC)
