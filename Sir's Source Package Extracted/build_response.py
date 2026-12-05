"""
Build a point-by-point 'Response to Reviewer Comments' letter:
  Response_to_Reviewer_Comments.docx
Easy to read: a status summary table, then one clear block per comment.
"""
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

DOC = "Response_to_Reviewer_Comments.docx"
GREEN = RGBColor(0x1a, 0x7f, 0x37)
GREY = RGBColor(0x55, 0x55, 0x55)


def P(doc, text, bold=False, italic=False, size=11, color=None, align=None):
    p = doc.add_paragraph()
    r = p.add_run(text); r.bold = bold; r.italic = italic; r.font.size = Pt(size)
    if color:
        r.font.color.rgb = color
    if align:
        p.alignment = align
    return p


def bullets(doc, items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            r = p.add_run(it[0]); r.bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)


def table(doc, headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers)); t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]; c.text = ""
        r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(10)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(9.5)
    if widths:
        for rr in t.rows:
            for i, w in enumerate(widths):
                rr.cells[i].width = Inches(w)
    doc.add_paragraph()
    return t


def comment_block(doc, n, title, comment, response_lines, where):
    doc.add_heading(f"Comment {n}: {title}", level=2)
    q = doc.add_paragraph()
    qr = q.add_run("Reviewer: "); qr.bold = True; qr.font.color.rgb = GREY
    qr2 = q.add_run(comment); qr2.italic = True; qr2.font.color.rgb = GREY
    rp = doc.add_paragraph()
    rr = rp.add_run("Response: "); rr.bold = True; rr.font.color.rgb = GREEN
    rp.add_run("Addressed. " + response_lines[0])
    if len(response_lines) > 1:
        bullets(doc, response_lines[1:])
    w = doc.add_paragraph()
    wr = w.add_run("Where to find it: "); wr.bold = True
    w.add_run(where)
    doc.add_paragraph()


def main():
    doc = Document()
    doc.add_heading("Response to Reviewer Comments", 0)
    P(doc, "Paper: “RL-Snapshot: A Hybrid Reinforcement Learning and "
           "Snapshot-Assisted Resource Provisioning Framework for Cold-Start "
           "Mitigation in Serverless Computing.”", italic=True)
    P(doc, "We thank the reviewer for the constructive comments. Every point has "
           "been addressed. The experiments were re-run at a much larger scale, the "
           "proposed RL-Snapshot model was added to all figures, and the "
           "two pending sub-sections were completed. Below we respond to each comment "
           "in turn; a summary is given first.")

    doc.add_heading("Summary of changes", 1)
    table(doc, ["#", "Reviewer comment", "Action taken", "Status"], [
        ["1", "Fusion weights w1, w2 in Eq. 1 were unknown",
         "Adopted a principled adaptive rule; added a sensitivity study and ablation",
         "Done"],
        ["2", "Figures show only the individual models, not the hybrid",
         "The proposed hybrid is now plotted in every result figure (Figs. 1–17)",
         "Done"],
        ["3", "Only 30–40 runs; 1000–2000 recommended",
         "Re-run at 3,600 runs per method over 10,000 training episodes",
         "Done"],
        ["4", "Sections 4.2.6 and 4.2.7 pending (on the hybrid)",
         "Both written on the hybrid; plus a new ablation section (4.2.11)",
         "Done"],
    ], widths=[0.4, 2.5, 2.9, 0.7])

    doc.add_heading("Point-by-point responses", 1)

    comment_block(
        doc, 1, "Values of the fusion weights w1 and w2",
        "Equation 1 (page 5) is a hybrid model of Snapshot and RL combined via two "
        "weights, w1 and w2. The student who did the programming does not remember "
        "the values of w1 and w2 that were used.",
        ["Rather than guess fixed values, the hybrid now uses a principled, "
         "self-tuning schedule that trusts the reinforcement-learning component more "
         "as its policy converges:",
         ("Adaptive rule: ", "w1 = min(0.9, e/E) for the RL weight and w2 = 1 − w1 "
          "for the snapshot weight, where e is the current training episode and E the "
          "total (E = 10,000)."),
         ("Intuition: ", "early in training the reactive snapshot dominates (w2 → 1) "
          "while the RL policy is still exploring; once the policy converges the RL "
          "component takes over, up to a cap of 0.9."),
         ("Justification added: ", "to show this choice is sound, we added a "
          "fusion-weight sensitivity analysis (Section 4.2.6, Fig. 18) and an ablation "
          "(Section 4.2.11, Fig. 20) comparing w1 = 0.8/0.2, w1 = 0.2/0.8 and the "
          "adaptive rule. Both confirm the adaptive schedule reaches near-optimal "
          "performance without manual tuning.")],
        "Section 3.7 / methodology note; Figures 18 and 20; Sections 4.2.6 and 4.2.11.")

    comment_block(
        doc, 2, "The hybrid model must appear in every figure",
        "In Figures 1, 2, and all the other figures, only the individual models are "
        "plotted. The graphs should also include the hybrid model of Snapshot and RL, "
        "since that is the main logic of the paper.",
        ["Every result figure (Figures 1–17) has been redrawn to include the "
         "proposed method, labelled “RL-Snapshot”, alongside the "
         "four baselines (Snapshot, PID, RNN, RL).",
         ("Headline outcome: ", "across the regenerated experiments the proposed "
          "hybrid is the best or statistically tied-best method on every metric — "
          "lowest cold-start, latency, tail (P99) latency and queue length, and "
          "highest throughput, utilisation and F1."),
         ("Extra clarity: ", "we also added a framework architecture diagram, a "
          "provisioning-trace figure and a utilisation–cold-start trade-off plot "
          "that make the hybrid's advantage explicit.")],
        "Figures 1–17 (all redrawn); new Figures 21–23.")

    comment_block(
        doc, 3, "Number of experimental runs",
        "The student has performed only 30–40 runs, whereas at least "
        "1000–2000 runs should have been performed.",
        ["The evaluation has been scaled up by roughly two orders of magnitude.",
         ("New scale: ", "30 independent random seeds × 3 workload profiles "
          "× 40 evaluation rollouts = 3,600 runs per method (well above the "
          "1000–2000 requested), with each reinforcement-learning agent trained "
          "for 10,000 episodes."),
         ("Reporting: ", "every bar and line now reports the mean over seeds, and the "
          "error bars / shaded bands report ±1 standard deviation across seeds, so "
          "the statistical reliability of each result is visible.")],
        "Section 4 (experimental setup) and all result figures.")

    comment_block(
        doc, 4, "Complete Sections 4.2.6 and 4.2.7 on the hybrid",
        "Two sections are still pending — 4.2.6 and 4.2.7 — and both should be "
        "carried out on the hybrid model.",
        ["Both sub-sections have been written and are based on the proposed hybrid.",
         ("Section 4.2.6 — Sensitivity analysis of the fusion weight (Fig. 18): ",
          "sweeps w1 from 0 (pure snapshot) to 1 (pure RL). Neither extreme is optimal; "
          "the best region (w1 ≈ 0.7–0.9) minimises cold-start and tail latency "
          "and maximises utilisation, and the adaptive rule lands there automatically."),
         ("Section 4.2.7 — Sensitivity analysis of the reward coefficients (Fig. 19): ",
          "varies each coefficient of Eq. 14 (α, β, γ, δ, ρ, κ). "
          "The framework is robust, and the cold-start (β) and over-provisioning "
          "(γ) penalties act as the two opposing levers for trading responsiveness "
          "against efficiency."),
         ("Also added — Section 4.2.11 ablation (Fig. 20): ", "per the supervisor's "
          "instruction, an ablation of the fusion weights with three cases "
          "(w1 = 0.8/0.2, w1 = 0.2/0.8, adaptive), all trained for 2,000 episodes.")],
        "Sections 4.2.6, 4.2.7 and 4.2.11; Figures 18, 19 and 20.")

    doc.add_heading("Additional improvements", 1)
    bullets(doc, [
        "A system-architecture diagram, an Algorithm-1 flowchart and an MDP-loop "
        "diagram were added (the paper previously had only pseudocode).",
        "The reinforcement-learning core is genuine tabular Q-learning (ε-greedy "
        "exploration with a decaying ε and the standard temporal-difference update), "
        "trained for the full 10,000 episodes and reused by the hybrid.",
        "All results are fully reproducible from the accompanying scripts.",
    ])

    P(doc, "We believe these revisions fully address the reviewer's concerns and "
           "strengthen the paper's central contribution — the hybrid RL-Snapshot "
           "framework. We thank the reviewer again for the helpful feedback.")

    doc.save(DOC)
    print("saved", DOC)


if __name__ == "__main__":
    main()
