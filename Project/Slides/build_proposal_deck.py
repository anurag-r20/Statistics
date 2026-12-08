"""Build the SECQUOIA deck on the STAT 546 project proposal (Project/Proposal, revision of December 7, 2026).

    .venv/bin/python Project/Slides/make_proposal_figures.py                              # figures
    ~/miniconda3/envs/pptx-tools/bin/python Project/Slides/build_proposal_deck.py          # source deck + manifest
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(wslpath -w Project/Slides/deliver.ps1)"

Uses the public authoring API of the secquoia-deck checkout ($SECQUOIA_DECK, default: a sibling of the
Statistics repository) and its v5.19 template, in the format of the language-model baselines deck
(Fault_Tolerant_Quantum_Algorithms/docs/slides/build_llm_deck.py). Every number is quoted from the proposal or
recomputed from Project/Results/pilot; the speaker notes say where.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DECK = Path(os.environ.get("SECQUOIA_DECK", PROJECT.parents[1] / "secquoia-deck"))
sys.path.insert(0, str(DECK / "scripts"))

import omml as M  # noqa: E402
from secquoia_deck import Deck, card, text  # noqa: E402

FIG = HERE / "figures"
OUT = HERE / "source" / "STAT546_Proposal_Deck.pptx"  # python-pptx source; deliver.ps1 saves the delivery copy
TITLE = "Multicanonical QAOA for sensor placement in water networks"
DATE = "December 7, 2026"
SRC = "Source: Project/Proposal/STAT546_Project_Proposal.tex (revision of December 7, 2026)"

d = Deck(DECK / "assets" / "SECQUOIA_Template.potx", footer="Multicanonical QAOA · STAT 546 project proposal",
         date=DATE, document_title=TITLE, keep_components=False)  # fmt: skip
d.prs._element.set("embedTrueTypeFonts", "1")
d.prs._element.set("saveSubsetFonts", "0")
d.prs.core_properties.author = "Anurag Ramesh"
d.prs.core_properties.subject = "STAT 546 project proposal: SAMC density of states inside constraint-preserving QAOA"


# ------------------------------------------------------------------ helpers (as in build_llm_deck.py)
def roles(slide):
    return {p.name: p for p in slide.placeholders}


def rich(ph, paras, size=None):
    """Replace a placeholder's text with paragraphs of (text, bold) runs."""
    from pptx.util import Pt

    tf = ph.text_frame
    tf.clear()
    for k, runs in enumerate(paras):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        for t, bold in runs:
            r = p.add_run()
            r.text = t
            r.font.bold = bold
            if size:
                r.font.size = Pt(size)


def R(v):
    return M.run(v)


def U(v):
    return M.upright(v)


def s(base, sub_):
    return M.sub(R(base), R(sub_) if sub_.isalpha() else U(sub_))


def total(lower, body):
    return M.nary("∑", lower, "", body, hide_sup=True)


def eq(slide, x, y, w, h, parts, *, size, name):
    """A native equation, left-justified (m:oMathPara with m:jc = left, as PowerPoint stores it)."""
    from lxml import etree

    box = M.equation(slide, x, y, w, h, parts, size=size, align="l")
    om = box._element.find(f".//{{{M.NSM}}}oMath")
    para = etree.Element(f"{{{M.NSM}}}oMathPara", nsmap={"m": M.NSM})
    jc = etree.SubElement(etree.SubElement(para, f"{{{M.NSM}}}oMathParaPr"), f"{{{M.NSM}}}jc")
    jc.set(f"{{{M.NSM}}}val", "left")
    om.addprevious(para)
    para.append(om)
    box.name = name
    return box


def spaced(shape, after_pt):
    from pptx.util import Pt

    for p in shape.text_frame.paragraphs:
        p.space_after = Pt(after_pt)
    return shape


def panel(slide, x, y, w, h, heading, lines, *, size=1500, name):
    """A card with an Aged-gold heading and a list of short lines."""
    card(slide, x, y, w, h).name = f"{name} card"
    text(slide, x + 0.22, y + 0.18, w - 0.44, 0.5, heading, size=1800, bold=True, color="accent1").name = \
        f"{name} heading"
    body = text(slide, x + 0.22, y + 0.78, w - 0.44, h - 0.95, "\n".join(lines), size=size)
    body.name = f"{name} body"
    spaced(body, 7)
    return body


# ------------------------------------------------------------------ 1. cover
cover = d.title(TITLE, presenter="Anurag Ramesh",
                affiliation="Davidson School of Chemical Engineering\nPurdue University, West Lafayette, IN",
                occasion="STAT 546 course project proposal", venue=f"West Lafayette, IN\n{DATE}")  # fmt: skip
d.set_notes(cover, [
    "A walk through the project proposal: what the algorithm is, why it should help, what the pilot shows, and the "
    "plan to December 12.",
    SRC + ". Pilot code and results: Project/Scripts/pilot and Project/Results/pilot.",
])  # fmt: skip

# ------------------------------------------------------------------ INTRODUCTION
s2 = d.content(
    "Annealing slows down where the gap closes, and the gap closes where almost all states live",
    kicker="INTRODUCTION · THE OBSTACLE",
    bullets=[
        "Run time grows like 1/gap², so a gap that closes exponentially makes annealing exponentially slow",
        "At a first-order transition the state must jump from the phase that holds almost every solution to one "
        "that holds very few",
        "Classical samplers meet the same wall; multicanonical sampling and SAMC weight each energy by 1/(number "
        "of states) and walk across it",
        "Recent analyses: where the quantum gap closes, and how small it gets, depends on the density of states, "
        "which they call intractable to compute",
    ],
    refs=["Jörg et al. (2010), EPL 89, 40004", "Villanueva, Najafi & Kappen (2023), J. Phys. A",
          "Liang, Liu & Carroll (2007), JASA 102, 305"],
)  # fmt: skip
d.set_notes(s2, [
    "Adiabatic theorem: total time scales like the inverse square of the minimum gap (proposal, Plain-language idea).",
    "Multicanonical (Berg & Neuhaus 1992) and SAMC (Liang, Liu & Carroll 2007) flatten the energy histogram.",
    "Villanueva et al. 2023 and Braida et al. 2025 tie the gap's position and size to the density of states.",
])  # fmt: skip

s3 = d.process(
    "The project moves the multicanonical idea from a classical sampler into the quantum Hamiltonian",
    [("Count", "SAMC estimates how many feasible solutions lie at each cost"),
     ("Transform", "Each cost becomes its normalized log-rank; the ranking is kept"),
     ("Fit", "A quadratic refit keeps the circuit as cheap as standard QAOA"),
     ("Run", "Anneal or QAOA on SV, MPS and IBM hardware"),
     ("Check", "Lean 4 proves the properties the method relies on")],
    kicker="INTRODUCTION · THE IDEA", heading_size=1700, body_size=1400,
    caption="No step uses the optimum: every quantity comes from counts that SAMC estimates.",
)  # fmt: skip
d.set_notes(s3, [
    "Pipeline of Section 1: density-of-states estimation, cost transform, quadratic surrogate, circuit training; three "
    "back ends (Section 2.10); Lean 4 proofs (Section 2.11). The baselines it must beat are on the next two method "
    "slides (Sections 2.8 and 2.9).",
])  # fmt: skip

# ------------------------------------------------------------------ PROBLEM FORMULATION
s4, ph = d.new_slide("Title Only")
d.set_placeholder(ph, "Kicker", "PROBLEM FORMULATION · WATER-NETWORK SENSOR PLACEMENT")
d.set_placeholder(ph, "Title", "Placing k sensors in a water network is a quadratic knapsack problem with known optima")
d.set_placeholder(ph, "References", ["Speziali et al. (2021), IEEE QCE · Water Distribution System Research Database"])
EQ = 2000
eq(s4, 0.70, 2.20, 1.0, 0.6, [U("min")], size=EQ, name="Objective label")
eq(s4, 1.75, 1.95, 5.9, 1.0, [R("C"), M.delim("(", ")", R("x")), U(" = "), total([R("i")], [s("c", "i"), s("x", "i")]),
                              U(" + "), total([M.delim("(", ")", R("i"), U(","), R("j")), U("∈"), R("E")],
                                              [s("w", "ij"), M.delim("(", ")", U("1 − "), s("x", "i")),
                                               M.delim("(", ")", U("1 − "), s("x", "j"))])],
   size=EQ, name="Objective")  # fmt: skip
eq(s4, 0.70, 3.40, 1.0, 0.6, [U("s.t.")], size=EQ, name="Constraint label")
eq(s4, 1.75, 3.20, 5.8, 1.0, [total([R("i")], [s("x", "i")]), U(" ≤ "), R("k"), U(",    "), s("x", "i"), U(" ∈ {0, 1}")],
   size=EQ, name="Constraint")  # fmt: skip
text(s4, 0.95, 4.55, 6.6, 1.2,
     "The second sum runs over the pipes (i, j): a pipe with no sensor at either end costs w_ij. "
     "c_i is the junction's demand plus a degree term; w_ij is the pipe's betweenness.", size=1400, muted=True).name = \
    "Formulation note"  # fmt: skip
panel(s4, 7.85, 1.95, 5.08, 4.30, "Instances",
      ["45 real networks, 12 to 964 junctions, each with a Gurobi optimum",
       "100 synthetic networks from my generator (pull request #20)",
       "The optimum always uses exactly k sensors, so we work on Fₖ = {x : |x| = k}, with C(n, k) placements"],
      size=1600, name="Instances")  # fmt: skip
d.set_notes(s4, [
    SRC + ", Section 2.1. Instances: QOpt-Constraint-Handling pull requests #19 (real networks) and #20 (synthetic).",
    "All knapsack weights are 1, so the constraint counts sensors; the optimum uses exactly k on every real network "
    "with at most 272 junctions and on every synthetic network.",
])  # fmt: skip

# ------------------------------------------------------------------ METHODS
s5, ph = d.new_slide("Title Only")
d.set_placeholder(ph, "Kicker", "METHOD · CONSTRAINT-PRESERVING DYNAMICS")
d.set_placeholder(ph, "Title", "A Dicke start and an XY mixer keep every state inside the feasible set")
d.set_placeholder(ph, "References", ["Hadfield et al. (2019), Algorithms 12, 34 · Wang et al. (2020), PRA 101, 012320",
                                     "Bärtschi & Eidenbenz (2019), FCT"])
eq(s5, 0.70, 2.05, 6.6, 0.9, [R("H"), M.delim("(", ")", R("s")), U(" = "), M.delim("(", ")", U("1 − "), R("s")),
                              M.frac(s("H", "M"), s("λ", "M")), U(" + "), R("s"), U(" "), R("f"),
                              M.delim("(", ")", s("H", "C"))], size=2400, name="Annealing Hamiltonian")  # fmt: skip
eq(s5, 0.70, 3.35, 6.6, 0.9, [s("H", "M"), U(" = −"), M.frac(U("1"), U("2")),
                              total([M.delim("(", ")", R("i"), U(", "), R("j")), U("∈"), R("M")],
                                    [s("X", "i"), s("X", "j"), U(" + "), s("Y", "i"), s("Y", "j")])],
   size=2400, name="XY mixer")  # fmt: skip
text(s5, 0.95, 4.75, 6.4, 1.2,
     "QAOA alternates the two halves: e^(−iγf(H_C)) and e^(−iβH_M), p times. Every variant uses f in [0, 1] and a "
     "mixer with ground energy −1.", size=1400, muted=True).name = "Dynamics note"  # fmt: skip
panel(s5, 7.85, 1.95, 5.08, 4.30, "Three choices",
      ["Start: the Dicke state, an equal superposition of all C(n, k) placements",
       "Mix: XX + YY swaps a sensor between two junctions, so the sensor count never changes",
       "Mixer graph M: complete graph (jump anywhere), pipe graph (slide along a pipe) or ring (hardware, MPS)"],
      size=1500, name="Choices")  # fmt: skip
d.set_notes(s5, [SRC + ", Section 2.2. The mixer commutes with the total Hamming weight, so the state stays in span Fₖ."])

s6 = d.picture_with_caption(
    "The transform keeps every solution's rank but replaces its cost by how many solutions are at least as good",
    str(FIG / "transform.png"), kicker="METHOD · THE MULTICANONICAL TRANSFORM",
    caption=["G(E): the number of feasible x with C(x) ≤ E", "v = log G(C(x)) / log |Fₖ|, 0 at a unique optimum",
             "fα = 1 − (1 − v)^α", "α = 1: the multicanonical case", "α → ∞: the threshold-QAOA oracle",
             "Only counts are needed, never the optimum"],
    refs=["Golden et al. (2021), IEEE QCE (threshold QAOA)"],
)  # fmt: skip
d.set_notes(s6, [
    SRC + ", Section 2.3. Strictly increasing in C, so the optimum and ranking are kept; invariant to any increasing "
    "rescaling of the cost. With several optima v > 0 at each, and the α → ∞ limit is the constant 1.",
])  # fmt: skip

s7 = d.figure(
    "Near the typical energy the log-count is an entropy, so the transform turns a jump into a smooth slide",
    str(FIG / "mechanism.png"), kicker="THEORY · WHY THE TRANSFORM HELPS",
    caption="Semiclassical energy per spin of the p = 3 model, −(1 − s)√(1 − m²) + s·f(m), with costs on [0, 1]. "
            "Left: two separated minima, so the state must tunnel. Right: one minimum, which leaves m = 0 "
            "continuously at s* = 1/(1 + 1/ln 2).",
)  # fmt: skip
d.set_notes(s7, [
    SRC + ", Section 2.3. Near the typical energy log G = N[ln 2 − m²/2 + O(m⁴)], so 1 − v = m²/(2 ln 2). With range w "
    "per spin the m² coefficient changes sign at s* = 1/(1 + w/ln 2): 0.409 for w = 1 (shown), 0.257 for the pilot's "
    "w = 2, where the numerics put the minimum gap at s = 0.26. At s* the m⁴ coefficient is s*·w/(24 ln 2) > 0.",
    "Globally: with u = artanh m the stationarity condition is sinh(u)/u = s·w/((1 − s) ln 2). The left side increases "
    "strictly from 1, so the minimum stays at m = 0 for s ≤ s* and is unique for s > s*, growing as √(s − s*). No "
    "distant minimum can take over.",
    "Figure: Project/Slides/make_proposal_figures.py, fig_mechanism (large-N formulas, not a simulation).",
])  # fmt: skip

s8, ph = d.new_slide("Title Only")
d.set_placeholder(ph, "Kicker", "METHOD · SAMC SUPPLIES THE COUNTS")
d.set_placeholder(ph, "Title", "SAMC learns the counts by stochastic approximation while it walks the feasible set")
d.set_placeholder(ph, "References", ["Liang, Liu & Carroll (2007), JASA 102, 305 · Robbins & Monro (1951)"])
eq(s8, 0.70, 2.00, 6.6, 0.8, [s("θ", "t+1"), U(" = "), s("θ", "t"), U(" + "), s("a", "t+1"),
                              M.delim("(", ")", M.sub(R("e"), [R("J"), M.delim("(", ")", s("x", "t+1"))]), U(" − "),
                                      R("π"))],
   size=2400, name="SAMC update")  # fmt: skip
panel(s8, 0.40, 2.95, 6.17, 3.30, "How it works",
      ["Swap moves: remove one sensor, add one elsewhere",
       "e_J marks the visited energy bin; π, the desired visit frequencies, is uniform",
       "θᵢ → log gᵢ + c; the constant is fixed because Σ gᵢ = C(n, k)",
       "Each step costs O(k + degree)"], size=1500, name="SAMC")  # fmt: skip
panel(s8, 6.76, 1.95, 6.17, 4.30, "The decisive test",
      ["Hide the counts of the best 10, 100 or 1000 solutions",
       "Fill in below the cutoff linearly or keep it flat",
       "If the gap survives the linear fill, the transform adds information beyond what SAMC found",
       "If it needs the hidden bins, SAMC has done the work"], size=1500, name="Truncation")  # fmt: skip
d.set_notes(s8, [
    SRC + ", Sections 2.4 and 3 (E2). Answers the obvious objection: if SAMC had to find the optimum to count it, why run "
    "QAOA at all?",
])  # fmt: skip

s9, ph = d.new_slide("Title Only")
d.set_placeholder(ph, "Kicker", "METHOD · FROM TRANSFORM TO CIRCUIT")
d.set_placeholder(ph, "Title", "A quadratic refit keeps the circuit cheap, and a small error in the counts moves the "
                               "gap only a little")
d.set_placeholder(ph, "References", ["Tibshirani (1996), JRSS B 58, 267 · Horn & Johnson (2013), Matrix Analysis"])
panel(s9, 0.40, 1.95, 6.17, 4.30, "Quadratic surrogate",
      ["Least squares on SAMC samples, equal weight per energy bin",
       "Pipe edges only: the same gates as standard QAOA",
       "All pairs: n(n − 1)/2 R_ZZ gates per layer; exact for k ≤ 2; R² = 0.96 to 0.99 in the pilot",
       "A Lasso picks extra pairs under a gate budget (as in HW5)"], size=1500, name="Surrogate")  # fmt: skip
card(s9, 6.76, 1.95, 6.17, 4.30).name = "Robustness card"
text(s9, 6.98, 2.13, 5.7, 0.5, "Robustness (Weyl)", size=1800, bold=True, color="accent1").name = "Robustness heading"
eq(s9, 7.00, 2.85, 5.7, 0.8, [M.delim("|", "|", s("Δ", "min"), M.delim("(", ")", R("f"), U("′")), U(" − "),
                                      s("Δ", "min"), M.delim("(", ")", R("f"))), U(" ≤ 2 "),
                              M.sub(M.delim("‖", "‖", R("f"), U("′"), U(" − "), R("f")), U("∞"))],
   size=2000, name="Weyl bound")  # fmt: skip
spaced(text(s9, 6.98, 3.85, 5.7, 2.2,
            "f′ is the transform built from the SAMC estimate Ĝ\n"
            "For α = 1 the error is ‖log Ĝ − log G‖∞ / log |Fₖ|, and log |Fₖ| grows with n\n"
            "For α < 1 errors at the typical energies are magnified: the price of a larger gap",
            size=1500), 7).name = "Robustness body"  # fmt: skip
d.set_notes(s9, [
    SRC + ", Sections 2.5 and 2.6. The e^θ weights of the first draft would rebuild the uniform measure, where the low "
    "tail that decides the gap has almost no weight; equal weight per bin fits the sup-norm error in the Weyl bound.",
    "Exactness for k ≤ 2 holds only with all pairs: a k = 2 state on two junctions with no pipe between them gets "
    "b₀ + bᵢ + bⱼ in the pipe-only fit. Some synthetic and hardware instances have k = 2.",
])  # fmt: skip

s10 = d.timeline(
    "The angles are trained with stochastic approximation and Langevin dynamics from the course",
    [("1", "SPSA", "Two loss evaluations per step for any number of angles; works where parameter shift does not"),
     ("2", "SGLD with SPSA gradients", "Injected noise and a falling temperature let the angles escape poor optima"),
     ("3", "COBYLA from TQA", "The usual practical choice, kept as a reference outside the course"),
     ("4", "α is not trained", "Minimizing E[fα] over α drives α to 0, so α is an experimental factor")],
    kicker="METHOD · TRAINING WITH COURSE METHODS", heading_size=1600, body_size=1400,
    refs=["Spall (1992), IEEE TAC 37, 332 · Welling & Teh (2011), ICML · Roy et al. (2022), Bernoulli 28, 1810",
          "Sack & Serbyn (2021), Quantum 5, 491"],
)  # fmt: skip
d.set_notes(s10, [
    SRC + ", Section 2.7. Loss: expected transformed cost from shots; for α = 1 the expected normalized log-rank, on "
    "the same scale for every network. SGLD against SPSA at equal circuit evaluations isolates the Langevin noise.",
    "SGLD step εₜ = aₜ and temperature Tₜ = T₀/ln(t + e). SPSA's own noise has variance about σ²/(2cₜ²) per component "
    "and adds about εₜ·Var(ĝₜ)/2 to the temperature, so εₜ/(cₜ²Tₜ) → 0 is needed. Spall's gains give εₜ/cₜ² ∝ t^−0.4, "
    "so a logarithmic Tₜ works; no run pairs a constant step with a shrinking cₜ. Runs report the effective temperature.",
    "The CVaR baseline (next slide) swaps this loss for the mean of the best fraction η of the sampled costs.",
])  # fmt: skip

# ------------------------------------------------------------------ BASELINES
sb = d.table(
    "Each baseline asks whether something simpler would do the same job",
    [["Baseline", "What it changes", "Question it answers", "Runs on"],
     ["Standard XY-QAOA", "Nothing: the scaled cost", "Does the transform help at all?", "SV, MPS, HW"],
     ["CVaR training", "Loss: mean of the best 10–25% of shots", "Rank in the loss or in the Hamiltonian?",
      "SV, MPS, HW"],
     ["Penalty QUBO", "ρ(|x| − k)², X mixer, all 2ⁿ states", "Is a constraint-keeping mixer needed?", "SV, MPS, HW"],
     ["Concave controls", "Power ½ or ¼, given the optimum", "Do the counts add anything?", "SV; HW (½)"],
     ["Linear rank", "G/|Fₖ|, without the logarithm", "Does the logarithm matter?", "SV"],
     ["Threshold QAOA", "A step at the optimum (α → ∞)", "Is the gain just a threshold?", "SV"],
     ["SA, PT, SAMC, Gurobi", "Classical solvers", "Is a quantum computer worth it here?", "CPU"]],
    kicker="METHOD · BASELINES", col_w=[2.75, 4.25, 4.03, 1.5], row_h=0.5, size=14, first_col=True,
    caption="One normalization for every arm. The controls get the optimum and the penalty arm its best ρ; the "
            "log-rank arm gets neither.",
    refs=["Barkoutsos et al. (2020), Quantum 4, 256 · Lucas (2014), Front. Phys. 2, 5 · Golden et al. (2021), IEEE QCE"],
)  # fmt: skip
d.set_notes(sb, [
    SRC + ", Section 2.8 and the Baselines row of Table 1.",
    "CVaR_η (η = 0.1, 0.25) is the mean of the best fraction η of the sampled costs. It puts the rank of the samples in "
    "the training loss, where the transform puts it in the Hamiltonian. It changes training only, so it enters E3, E3b "
    "and E4 but not the gap study E2. CVaR training of the log-rank and penalty circuits is also run.",
    "HW = IBM hardware. Classical solvers are compared by time to solution in E3, with the SAMC cost counted.",
])  # fmt: skip

sp, ph = d.new_slide("Title Only")
d.set_placeholder(ph, "Kicker", "METHOD · THE PENALTY BASELINE")
d.set_placeholder(ph, "Title", "The penalty baseline is tuned at its exact threshold, and even there the cost keeps "
                               "only 1 to 2% of the range")
d.set_placeholder(ph, "References", ["Roch et al. (2023), ACM TQC 4 · Hen & Spedalieri (2016), PR Applied 5, 034007",
                                     "Ramesh, Sundar, Dupont & Bernal Neira, quantum preconditioning (manuscript)"])
card(sp, 0.40, 1.95, 6.17, 4.30).name = "Threshold card"
text(sp, 0.62, 2.13, 5.7, 0.5, "Where feasibility starts", size=1800, bold=True, color="accent1").name = \
    "Threshold heading"
PEQ = 1800
eq(sp, 0.64, 2.70, 5.7, 0.6, [s("C", "ρ"), M.delim("(", ")", R("x")), U(" = "), R("C"), M.delim("(", ")", R("x")),
                              U(" + "), R("ρ"), M.sup(M.delim("(", ")", M.delim("|", "|", R("x")), U(" − "), R("k")),
                                                      U("2"))],
   size=PEQ, name="Penalized cost")  # fmt: skip
eq(sp, 0.64, 3.35, 5.7, 1.0, [M.sup(R("ρ"), U("*")), U(" = "),
                              M.func([M.lim_low([U("max")], [R("m"), U(" ≠ "), R("k")])],
                                     [M.frac([M.subsup(R("C"), R("k"), U("*")), U(" − "),
                                              M.subsup(R("C"), R("m"), U("*"))],
                                             [M.sup(M.delim("(", ")", R("m"), U(" − "), R("k")), U("2"))])])],
   size=PEQ, name="Exact threshold")  # fmt: skip
spaced(text(sp, 0.62, 4.50, 5.7, 1.7,
            "C*ₘ is the best cost with exactly m sensors. Above ρ*, every minimizer is feasible and optimal; "
            "below it, none is (Lean T8)\n"
            "Gurobi gives ρ* on all 190 instances, up to 964 junctions; ρ* > 0 on the 95 smaller budgets\n"
            "Worst case, no solver: ρ* ≤ ρ_det = maxᵢ max(cᵢ, Wᵢ − cᵢ) (T9)",
            size=1400), 6).name = "Threshold body"  # fmt: skip
card(sp, 6.76, 1.95, 6.17, 4.30).name = "Squeeze card"
text(sp, 6.98, 2.13, 5.7, 0.5, "Cost against penalty", size=1800, bold=True, color="accent1").name = "Squeeze heading"
eq(sp, 7.00, 2.70, 5.7, 1.0, [R("κ"), M.delim("(", ")", R("ρ")), U(" = "),
                              M.frac([M.sub(U("max"), s("F", "k")), U(" "), R("C"), U(" − "),
                                      M.sub(U("min"), s("F", "k")), U(" "), R("C")],
                                     [M.sub(U("max"), R("x")), U(" "), s("C", "ρ"), U(" − "),
                                      M.sub(U("min"), R("x")), U(" "), s("C", "ρ")])],
   size=PEQ, name="Squeeze fraction")  # fmt: skip
spaced(text(sp, 6.98, 3.85, 5.7, 2.35,
            "The share of the scaled range left to the cost; κ = 1 for the XY arms\n"
            "Above ρ*, the minimum gap is at most κ times the standard arm's final gap\n"
            "Measured at ρ*: median κ = 0.007 (real), 0.024 (synthetic)\n"
            "Grid: ρ/ρ* = 0 to 8 and ρ_det if ρ* > 0; ρ/ρ_det = 0 to 1 if ρ* ≤ 0",
            size=1400), 6).name = "Squeeze body"  # fmt: skip
d.set_notes(sp, [
    SRC + ", Section 2.9. The penalty arm starts in |+⟩ⁿ with the transverse-field mixer, so it moves through all 2ⁿ "
    "bit strings. ρ* follows from min over x of C_ρ = min over m of [C*ₘ + ρ(m − k)²]; the search over m stops once "
    "(C*ₖ − min C)/(m − k)² falls below the running maximum. Wᵢ is the total betweenness of the pipes at junction i.",
    "ρ_det needs only nonnegative pipe weights: removing sensor i changes C by at most Wᵢ − cᵢ and adding it by at "
    "most cᵢ. The cᵢ can be negative; 12 real instances on six networks (CA1, EPANET Net 2, Nineteen Pipe, Modified "
    "Nineteen Pipe, PA1, WA1) have some cᵢ < 0, from negative junction demands, so the earlier max(cᵢ, Wᵢ) was wrong.",
    "Measured on all 190 instances (Project/Results/thresholds, December 5), every Gurobi solve proven optimal: the "
    "smaller budget of every network binds (ρ* > 0, 95 instances); the larger never does (28 tied, 67 slack). On "
    "binding instances ρ_det/ρ* has median 16.6 (real) and 7.4 (synthetic), range 2.2 to 142, and m* = k + 1 always. "
    "κ(ρ*) has median 0.007 and 0.024; on the 17 binding instances in SV range it is 0.036 to 0.18.",
    "The grid stays in units of ρ* on binding instances because ρ_det/ρ* runs from 2.2 to 142, so a ρ_det grid would miss "
    "the region just above ρ*. Tied and slack instances use ρ/ρ_det in {0, 0.01, 0.03, 0.1, 0.3, 1} and are reported "
    "separately. The penalty alone spans ρ·max(k, n − k)², so κ falls as ρ or n grows.",
    "The three-threshold analysis follows the preconditioning manuscript (Quantum-Preconditioning-For-Constrained-"
    "Optimization-Problems, penalty parameter analysis): for balanced bipartitioning with weights in [0, 2] the "
    "worst-case and almost-sure thresholds are n/4, while the per-instance threshold, found by enumeration, has a "
    "median near 0.35 in spin units. Here the per-instance threshold is exact from Gurobi.",
    "At s = 1 the gap is the difference of the two lowest values of f; above ρ* the second-best feasible solution caps "
    "it at κ(ρ) times the standard XY arm's final gap, and the minimum gap cannot exceed the final one.",
    "Where it runs: SV in the full 2ⁿ space (grid to 20 qubits, best ρ to about 24); MPS at 30 to 100 qubits, where "
    "the |x|-dependent penalty layer is an exact MPO of bond dimension n + 1 but Aer applies n(n − 1)/2 long-range "
    "gates; hardware through a swap network with 3n(n − 1)/2 two-qubit gates per layer.",
])  # fmt: skip

# ------------------------------------------------------------------ PILOT RESULTS
s11 = d.figure(
    "In mean-field models the transform removes one first-order transition but not every one",
    str(FIG / "meanfield.png"), kicker="RESULTS · PILOT, MEAN-FIELD MODELS",
    caption="Exact minimum gaps on the pilot's scale (cost on [−1, 1] per spin). Left: the standard gap closes "
            "exponentially, the transformed one stays O(1). Right: α = 1 does not help the planted model; α = 0.3 "
            "delays the collapse.",
)  # fmt: skip
d.set_notes(s11, [
    "Recomputed with Project/Scripts/pilot/dos_alpha.py; the values match the proposal's pilot table (for example "
    "N = 256: 9.7e-7 standard, 0.48 at α = 1, 1.61 at α = 0.3).",
    "At k = n/2 (not shown) the standard cost already has a polynomial gap and the transform hurts.",
])  # fmt: skip

s12 = d.figure(
    "On water networks the transformed gap is larger, and its gain over the standard cost grows with size",
    str(FIG / "networks.png"), kicker="RESULTS · PILOT, WATER NETWORKS",
    caption="Complete-graph XY mixer, exact density of states. Left: 1.6 to 11 times the standard gap and 1.2 to 1.7 "
            "times the best control. Right: geometric means 2.9×, 4.2×, 8.8× at 10, 20, 30 junctions; only three "
            "networks at 30, so a hint.",
)  # fmt: skip
d.set_notes(s12, [
    "Left: Project/Results/pilot/wdn_gap_pilot_run2.txt. Right: Project/Results/pilot/sweep/ALL.txt; over the "
    "square-root control the gains are 1.12×, 1.34×, 1.34×.",
    "Much of the gain over the standard cost comes from stretching the low-energy end, which concave controls also "
    "do; the controls are given the exact optimum.",
])  # fmt: skip

# ------------------------------------------------------------------ PLAN
s13, ph = d.new_slide("Title Only")
d.set_placeholder(ph, "Kicker", "PLAN · THREE BACK ENDS")
d.set_placeholder(ph, "Title", "Three back ends answer three questions: exact behaviour, larger sizes and real noise")
d.set_placeholder(ph, "References", ["Vidal (2003), PRL 91, 147902 · Javadi-Abhari et al. (2024), arXiv:2405.08810"])
for k, (head, lines) in enumerate([
    ("SV: exact", ["Exact state in the C(n, k)-dimensional feasible subspace",
                   "Sparse to 5×10⁵ states, matrix-free to 2.5×10⁶",
                   "Penalty arm: all 2ⁿ states, to about 24 qubits",
                   "Aer statevector checks the hardware circuits, with a device noise model"]),
    ("MPS (Aer): larger", ["A chain of tensors whose bond dimension caps the entanglement",
                           "Ring mixer and pipe-only phase layer, 30 to 100 qubits",
                           "Penalty arm: a stretch goal, since long-range gates are the hard case",
                           "Kept only if stable across bond dimension 32, 64, 128 and equal to SV where both run"]),
    ("Hardware: noise", ["IBM Open Plan, 10 minutes", "Networks of 10 and 12 junctions, depth 1 and 2",
                         "Block 1 (100 circuits) is the core; blocks 2 and 3 are a stretch goal",
                         "Tests noise and leakage, not the gap"]),
]):
    panel(s13, 0.40 + k * 4.25, 1.95, 4.03, 4.30, head, lines, size=1400, name=f"Back end {k + 1}")
d.set_notes(s13, [SRC + ", Section 2.10 and experiments E3, E3b and E4. The Dicke state is an exact MPS of bond "
                  "dimension min(k, n − k) + 1; qubits are ordered by reverse Cuthill–McKee to shorten the pipes "
                  "along the chain. The penalty arm needs all 2ⁿ amplitudes in SV (a 2²⁴ vector is 134 MB)."])  # fmt: skip

s14, ph = d.new_slide("Title Only")
d.set_placeholder(ph, "Kicker", "PLAN · HARDWARE EXPERIMENT")
d.set_placeholder(ph, "Title", "The hardware runs are a blocked experiment, and block 1 alone is a complete comparison")
d.set_placeholder(ph, "References", ["Bonet-Monroig et al. (2018), PRA 98, 062339 · Nation et al. (2021), PRX "
                                     "Quantum 2, 040326"])  # fmt: skip
panel(s14, 0.40, 1.95, 6.17, 4.30, "Design",
      ["Ten networks of 10 and 12 junctions, k = 2 or 3: six binding, four slack, reported apart",
       "Core arms: standard cost, log-rank surrogate, square-root control",
       "Added arms: CVaR training, and the penalty at its best ρ",
       "Depth 1 and 2, arms in random order, 4000 shots",
       "Block 1: 10 × 5 × 2 = 100 circuits, the core result; blocks 2 and 3 are a stretch goal"],
      size=1500, name="Design")  # fmt: skip
panel(s14, 6.76, 1.95, 6.17, 4.30, "Measures",
      ["Probability of the optimum and approximation ratio",
       "Feasible fraction; keep only shots with |x| = k",
       "Readout errors mitigated with M3",
       "Same circuits on noisy SV: where they agree, simulation carries larger sizes",
       "If 100 do not fit, slack instances go first: the 6 binding keep every arm (60)"], size=1500, name="Measures")  # fmt: skip
d.set_notes(s14, [
    SRC + ", experiment E4. Low-depth circuits test samples under noise, not the adiabatic gap.",
    "Blocks 2 and 3 repeat block 1 on later calibrations to block drift. They are stretch goals because Open Plan queue "
    "times are outside the plan's control; block 1 on its own is a complete randomized comparison.",
    "Instances (December 7): six binding (rho* > 0), two synthetic 10-junction networks with k = 2 and four 12-junction "
    "ones from the same generator (k = 2 and 3), and four slack (rho* < 0), three 10-junction synthetic networks and "
    "Fourteen Pipe. The generator's larger budget is the unconstrained optimum's sensor count, so it is slack by "
    "construction and the penalty arm's best rho there is 0. The binding 14-junction Nineteen Pipe instances were "
    "dropped at the December 7 gate (443 to 648 two-qubit gates on Fez, 26 to 34% of shots left in F_k).",
    "The first job measures QPU time per circuit, and the rest of the 10 minutes is allocated from it. The penalty "
    "arm's swap-network phase layer has 3n(n − 1)/2 two-qubit gates (135 to 198 at 10 to 12 junctions); it runs only "
    "at depths where its noisy-simulation probability of the optimum beats uniform sampling of Fₖ.",
])  # fmt: skip

s15 = d.table(
    "Lean 4 proves the statements the method relies on, not the floating-point code",
    [["", "Statement", "Why it matters"],
     ["T1", "|Fₖ| = C(n, k); each XY term maps Fₖ into Fₖ", "The circuit never leaves the feasible set"],
     ["T2", "fα in [0, 1], increasing in C, unchanged by rescaling C", "The optimum and the ranking are kept"],
     ["T3", "fα → threshold oracle as α → ∞ (unique optimum)", "Links the family to threshold QAOA"],
     ["T4", "For k ≤ 2 every function on Fₖ is an all-pairs quadratic", "The all-pairs surrogate is exact there"],
     ["T5", "Eigenvalue shift ≤ δ gives gap shift ≤ 2δ", "The robustness bound (Weyl from Mathlib, else assumed)"],
     ["T6", "The m² term changes sign at s* = 1/(1 + w/ln 2); the m⁴ term is positive",
      "The transition is continuous (global form: stretch)"],
     ["T7", "The SAMC update keeps Σθ fixed; normalization removes c", "The counts are well defined"],
     ["T8", "ρ > ρ*: every minimizer of C_ρ is feasible; ρ < ρ*: none is", "The penalty baseline is tuned right"],
     ["T9", "Pipe weights ≥ 0 give ρ* ≤ ρ_det = maxᵢ max(cᵢ, Wᵢ − cᵢ)", "A worst case that needs no solver"]],
    kicker="PLAN · LEAN 4 VERIFICATION", col_w=[0.8, 6.55, 5.18], row_h=0.42, size=13, first_col=True,
    caption="T1 to T4 and T7 are short facts; T6, T8 and T9 carry arguments. No sorry; each has a Python property test.",
)  # fmt: skip
d.set_notes(s15, [SRC + ", Section 2.11 and E5. The project pins Mathlib v4.33.0, the release of Gurobi_QP/PenaltyProof. "
                  "Lean does not check SAMC convergence or the numerical code. T9: with wᵢⱼ ≥ 0 and cᵢ of either sign, every infeasible x has a one-bit "
                  "neighbour with a smaller C_ρ once ρ > ρ_det."])  # fmt: skip

s16 = d.table(
    "Five experiments, each answering one question",
    [["", "Question", "How it is answered"],
     ["E1", "Does the m² analysis predict s* and the α < 1 regime?", "Exact mean-field models, n in the thousands"],
     ["E2", "Does the gap gain grow with size with SAMC counts?", "Water networks, truncation test, penalty sweep"],
     ["E3", "Better samples at fixed depth, and at 30 to 100 junctions?", "SV against CVaR and penalty arms, then MPS"],
     ["E4", "Does the advantage survive real noise?", "Hardware block 1 and noisy SV; two more blocks if time"],
     ["E5", "Are T1 to T9 proved?", "The Lean build with no sorry"]],
    kicker="PLAN · EXPERIMENTS", col_w=[0.8, 6.4, 5.33], row_h=0.6, size=15, first_col=True,
    caption="Paired comparisons across instances (Wilcoxon, Holm), bootstrap intervals for scaling exponents.",
)  # fmt: skip
d.set_notes(s16, [SRC + ", Section 3."])

s17 = d.table(
    "Eight days, with a decision gate on each of December 6, 7, 8 and 9",
    [["Day", "Work"],
     ["Dec 5", "Loader, SV simulators (feasible and 2ⁿ), SAMC, with tests; ρ* on every instance; Aer; Lean T2, T6"],
     ["Dec 6", "E1, E2, truncation, penalty sweep; Lean T1, T3, T7, T8; write methods. Gate: does SAMC keep the gain?"],
     ["Dec 7", "Surrogates; QAOA with SPSA, SGLD, COBYLA on mean and CVaR; hardware arms on noisy SV; T4; write E1, E2"],
     ["Dec 8", "Hardware block 1; MPS for the XY arms; Lean T5, T9; write E3. Gate: budget for blocks 2 and 3"],
     ["Dec 9", "Property tests. Stretch: hardware blocks 2, 3; penalty arm on MPS; global T6, Weyl. Write hardware, MPS"],
     ["Dec 10–12", "Complete draft Dec 10; revision Dec 11; proofreading and submission Dec 12"]],
    kicker="PLAN · SCHEDULE", col_w=[1.6, 10.93], row_h=0.6, size=14, first_col=True,
)  # fmt: skip
d.set_notes(s17, [SRC + ", Section 4, including the decision gates. The paper is written as results arrive, so the "
                  "complete draft exists on December 10. A stretch goal not finished on December 9 is left to future "
                  "work."])  # fmt: skip

# ------------------------------------------------------------------ CONCLUSIONS
s18 = d.content(
    "The pilot is mixed, and the plan is built to report the negative cases",
    kicker="CONCLUSIONS · RISKS AND LIMITS",
    refs=[SRC.replace("Source: ", "")],
)  # fmt: skip
rich(roles(s18)["Content"], [
    [("Not every transition: ", True), ("the transform hurts the planted model at k = n/2", False)],
    [("Partly stretching: ", True), ("concave controls also widen the low end; the counts add 1.2 to 1.7×", False)],
    [("A trade-off: ", True), ("α < 1 gives larger exact gaps but magnifies errors in the counts", False)],
    [("The mixer: ", True), ("with pipe-only mixers the mixer can be the bottleneck (Test network, gaps near 10⁻⁸)", False)],
    [("Scale: ", True), ("up to 32 junctions the gaps are not yet exponential; the size sweep decides", False)],
    [("Baselines: ", True), ("a tuned penalty may win at small sizes; it gets its best ρ and every size is reported",
                             False)],
])  # fmt: skip
d.set_notes(s18, [SRC + ", pilot paragraph and decision gates."])

s19 = d.closing(
    "SAMC's counts reshape the cost; SV, MPS, hardware and Lean test what that buys",
    presenter="Anurag Ramesh",
    contact_links=[("rames102@purdue.edu", "mailto:rames102@purdue.edu"), ("secquoia.github.io", "https://secquoia.github.io/")],
    takeaways="SAMC's counts enter the Hamiltonian; no optimum needed\n"
              "The gap gain grows with size; truncation decides\n"
              "Standard, CVaR and penalty QAOA set the bar",
)  # fmt: skip
d.set_notes(s19, "Takeaways for questions. SV, MPS and hardware test the method and Lean checks its statements. Backup "
                 "slides follow: changes after review, factors, glossary.")  # fmt: skip

# ------------------------------------------------------------------ BACKUP
d.appendix(note="Changes after review · factors · glossary", title="Backup")

s21 = d.table(
    "An external review found seven errors in the first draft, and each is fixed",
    [["First draft", "Revision"],
     ["α → 0 approaches threshold QAOA", "α → ∞ is the threshold limit, and only for a unique optimum"],
     ["Two normalizations mixed", "One convention: s* = 0.409 on [0, 1], 0.257 on the pilot's [−1, 1]"],
     ["α adapted on E[fα]", "Degenerate (drives α → 0); α is now an experimental factor"],
     ["Surrogate weighted by e^θ", "Equal weight per energy bin; tempered weights as a check"],
     ["Same gate count for every surrogate", "Only for the pipe-only fit; all pairs need n(n − 1)/2 R_ZZ"],
     ["Truncation fill undefined", "Two rules: linear and flat"],
     ["2.5×10⁶ states with the complete mixer", "Sparse to 5×10⁵, matrix-free beyond; QAOA to 5×10⁴"]],
    kicker="BACKUP · REVIEW", col_w=[4.6, 7.93], row_h=0.5, size=14, first_col=True,
)  # fmt: skip
d.set_notes(s21, "Review by Gemini Antigravity, December 4; each point was checked against the text and the pilot code.")

s22 = d.table(
    "The experiments vary seven factors",
    [["Factor", "Levels"],
     ["Instances", "SV: real and synthetic (penalty arm to 24 qubits); MPS: 30 to 100 junctions; hardware: 10 to 12, binding and slack"],
     ["Mixer", "XY on the complete graph, pipe graph or ring; transverse field for the penalty arm"],
     ["Cost", "Identity; fα (α = 1, 0.5, 0.3); concave controls; linear rank; threshold; penalty, ρ/ρ* 0 to 8 or ρ/ρ_det 0 to 1"],
     ["Density of states", "Exact; SAMC with budget B; SAMC truncated at E_c, linear or flat fill"],
     ["Phase layer", "Exact f(H_C); pipe-only, all-pairs or Lasso surrogate"],
     ["Trainer and loss", "SPSA; SGLD with SPSA gradients; COBYLA (reference); the mean or CVaR at η = 0.1, 0.25"],
     ["Back end", "SV; MPS with bond dimension 32, 64, 128; IBM hardware"]],
    kicker="BACKUP · FACTORS", col_w=[2.9, 9.63], row_h=0.5, size=14, first_col=True,
)  # fmt: skip
d.set_notes(s22, SRC + ", factor table.")

s23 = d.content(
    "Eleven terms carry most of the proposal",
    kicker="BACKUP · GLOSSARY",
)  # fmt: skip
rich(roles(s23)["Content"], [
    [("Density of states g(E): ", True), ("the number of feasible solutions with cost E; G(E) counts cost ≤ E", False)],
    [("Minimum gap: ", True), ("smallest energy difference between the two lowest levels along the anneal", False)],
    [("Dicke state: ", True), ("equal superposition of all bit strings with exactly k ones", False)],
    [("XY mixer: ", True), ("swaps the values of two qubits, so the number of ones is kept", False)],
    [("SAMC: ", True), ("MCMC that learns log g by stochastic approximation and visits every energy equally", False)],
    [("SPSA / SGLD: ", True), ("two-evaluation gradient estimate / gradient steps plus Gaussian noise", False)],
    [("MPS bond dimension: ", True), ("size of the tensors that link neighbours; larger holds more entanglement", False)],
    [("Symmetry verification: ", True), ("discarding shots that break a known symmetry, here |x| = k", False)],
    [("CVaR: ", True), ("the mean of the best fraction η of the sampled costs, used as a training loss", False)],
    [("Penalty threshold ρ*: ", True), ("the smallest penalty above which every minimizer is feasible", False)],
    [("Lean 4 / Mathlib: ", True), ("a proof assistant and its library; a proof compiles only if every step checks", False)],
], size=15)  # fmt: skip
d.set_notes(s23, "Definitions follow the proposal's notation.")

OUT.parent.mkdir(parents=True, exist_ok=True)
d.save(OUT)
print("wrote", OUT, "with", len(d.prs.slides), "slides")

# Delivery manifest (secquoia-deck NEW_TALKS.md, version 1): no discussion builds; the PDF must keep each slide title
# as text. One short phrase per slide, taken from the start of the title so it stays in one PDF text span.
phrases = ["Multicanonical QAOA for sensor", "Annealing slows down where", "The project moves the multicanonical",
           "Placing k sensors in", "A Dicke start and", "The transform keeps every", "Near the typical energy",
           "SAMC learns the counts", "A quadratic refit keeps", "The angles are trained", "Each baseline asks whether",
           "The penalty baseline is tuned", "In mean", "On water networks the", "Three back ends answer",
           "The hardware runs are", "Lean 4 proves the", "Five experiments, each", "Eight days, with",
           "The pilot is mixed", "counts reshape the cost", "Backup", "An external review found",
           "The experiments vary seven", "Eleven terms carry most"]
assert len(phrases) == len(d.prs.slides), (len(phrases), len(d.prs.slides))
CLOSING = phrases.index("counts reshape the cost") + 1
checks = [{"page": k, "text": p} for k, p in enumerate(phrases, 1)]
checks += [{"page": CLOSING, "text": "rames102@purdue.edu", "target": "mailto:rames102@purdue.edu"},
           {"page": CLOSING, "text": "secquoia.github.io", "target": "https://secquoia.github.io/"}]
manifest = {"version": 1, "title": TITLE, "builds": [], "pdf": {"checks": checks}}
OUT.with_suffix(".json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", OUT.with_suffix(".json"))
