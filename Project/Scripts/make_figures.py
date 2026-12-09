"""Figures for the paper, written to Project/Figures/ as PDF.

    .venv/bin/python Project/Scripts/make_figures.py            # all figures
    .venv/bin/python Project/Scripts/make_figures.py e3 e4      # some of them

fig_e1   p-spin minimum gap against N, the classical minimizer m*(s), and the semiclassical energy at the transition
fig_e2   SAMC error in v against steps (binning bias against Monte Carlo error), and the gap each estimate keeps
fig_e3   trained P_opt against depth, and the trainers' loss curves at p = 8
fig_pen  kappa(rho*) against n on binding instances, and the trained penalty arm against rho / rho*
fig_e4   device against noisy simulation, per circuit: feasible fraction and post-selected P_opt

Colours: the reference palette of the dataviz skill in its fixed slot order (slots 1 to 4 on lines, at most three
hues on scatters), the standard cost in neutral grey; markers and direct labels carry identity as well.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Scripts"))
from mcqaoa import meanfield as MF  # noqa: E402

RES = ROOT / "Results"
OUT = ROOT / "Figures"

S1, S2, S3, S4, S5, S6, S7 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"
GREY = "#666666"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
WIDTH = 6.7  # \textwidth in inches at 0.9in margins

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
    "lines.markersize": 4.5, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
RING = dict(markeredgecolor="white", markeredgewidth=0.7)


def save(fig, name: str) -> None:
    """PDF for the paper; FIG_PNG=<dir> also writes a PNG preview there."""
    fig.savefig(OUT / f"{name}.pdf")
    if os.environ.get("FIG_PNG"):
        fig.savefig(Path(os.environ["FIG_PNG"]) / f"{name}.png", dpi=150)


def panel(ax, letter: str) -> None:
    ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            fontweight="bold", color=INK)


def end_label(ax, x, y, text, color=INK, dx=4, dy=0, ha="left") -> None:
    """A direct label at a line's end, in text ink (the mark beside it carries the colour)."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center", ha=ha, fontsize=7,
                color=color)


def jsonl(path: Path) -> pd.DataFrame:
    return pd.DataFrame([json.loads(line) for line in path.read_text().splitlines() if line.strip()])


def gmean(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.exp(np.mean(np.log(x))))


# ------------------------------------------------------------------------------------------------ E1

def fig_e1() -> None:
    gaps = pd.read_csv(RES / "e1" / "gaps.csv")
    mag = pd.read_csv(RES / "e1" / "pspin_magnetization.csv")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.05), gridspec_kw=dict(wspace=0.42))

    # (a) minimum gap against N
    ax = axes[0]
    floor = 1e-7
    arms = [("std", "standard", GREY, "o"), ("a=1", r"$\alpha=1$", S1, "s"), ("a=0.5", r"$\alpha=0.5$", S2, "^"),
            ("a=0.3", r"$\alpha=0.3$", S3, "D")]
    for t, label, c, mk in arms:
        d = gaps[(gaps.model == "pspin") & (gaps["transform"] == t)].sort_values("size")
        g = np.where(d.resolved & (d.gap > floor), d.gap, floor)
        ax.plot(d["size"], g, color=c, marker=mk, ms=3.8, **RING, label=label)
    ax.axhline(floor, color=AXIS, lw=0.6)
    ax.text(2**12, floor * 1.7, "search resolution", fontsize=6.5, color=INK2, ha="right")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("spins $N$")
    ax.set_ylabel(r"minimum gap $\Delta_{\min}$")
    ax.set_ylim(5e-8, 6e-2)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.1), handlelength=1.6, borderaxespad=0.2)
    ax.set_title("$p$-spin, $p=3$", loc="left", color=INK)
    panel(ax, "a")

    # (b) where the ground state sits: classical minimizer against the quantum ground state at N = 4096
    ax = axes[1]
    for alpha, c in [(None, GREY), (1.0, S1)]:
        path = MF.classical_path(MF.pspin_landscape(3, alpha), n_s=801, n_x=8001)
        ax.plot(path.s, path.x_star, color=c)
    ax.plot(mag.s[::4], mag.m_quantum[::4], ls="none", marker="o", ms=3.2, color=S1, **RING,
            label=r"$N=4096$")
    ax.axvline(MF.s_star(1.0), color=AXIS, lw=0.6)
    ax.text(MF.s_star(1.0) - 0.02, 0.93, r"$s^*$", fontsize=7, color=INK2, ha="right")
    # lines labelled directly: every free corner is narrower than a three-entry legend
    ax.text(0.635, 0.45, "standard", fontsize=7, color=INK2, ha="left", va="center")
    ax.text(MF.s_star(1.0) - 0.03, 0.55, r"$\alpha=1$", fontsize=7, color=INK2, ha="right", va="center")
    ax.set_xlabel("$s$")
    ax.set_ylabel("magnetization of the minimum")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.03, 1.05)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), handlelength=0.6, handletextpad=0.3, borderpad=0.1,
              borderaxespad=0.2)
    ax.set_title("minimizer and ground state", loc="left", color=INK)
    panel(ax, "b")

    # (c) semiclassical energy along m: a barrier for the standard cost at its jump, none for alpha = 1
    ax = axes[2]
    m = np.linspace(-0.2, 1.0, 1201)
    std = MF.pspin_landscape(3, None)
    p_std = MF.classical_path(std, n_s=801, n_x=8001)
    e = std.energy(m, p_std.s_jump)
    ax.plot(m, e - e.min(), color=GREY, label=f"standard, $s={p_std.s_jump:.2f}$")
    lr = MF.pspin_landscape(3, 1.0)
    for s, ls in [(0.45, "-")]:
        e = lr.energy(m, s)
        ax.plot(m, e - e.min(), color=S1, ls=ls, label=rf"$\alpha=1$, $s={s:.2f}$")
    ax.set_xlabel("magnetization $m$")
    ax.set_ylabel(r"$e_s(m)-\min_m e_s$")
    ax.set_ylim(-0.003, 0.06)
    ax.legend(loc="upper left", handlelength=1.6, borderaxespad=0.2)
    ax.set_title("semiclassical energy", loc="left", color=INK)
    panel(ax, "c")
    save(fig, "fig_e1")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ E2

def fig_e2() -> None:
    samc = jsonl(RES / "e2" / "samc.jsonl")
    # one row per chain: the tail-archive reruns repeat a plain chain (same instance, budget and seed)
    samc = samc[(samc.hidden == 0) & samc.v_err_total.notna()].drop_duplicates(["name", "budget", "seed"])
    per = pd.read_csv(RES / "e2" / "per_instance.csv")
    per = per[(per.mixer == "complete") & per["samc7 a=1"].notna()]  # the 18 gate instances
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1), gridspec_kw=dict(wspace=0.32, width_ratios=[1, 1.55]))

    # (a) error in v against SAMC steps
    ax = axes[0]
    by = samc.groupby("budget")
    for col, label, c, mk in [("v_err_total", "total, against exact $v$", S1, "o"),
                              ("v_err_mc", "Monte Carlo, against binned $v$", S2, "s")]:
        q = by[col].quantile([0.25, 0.5, 0.75]).unstack()
        ax.fill_between(q.index, q[0.25], q[0.75], color=c, alpha=0.15, lw=0)
        ax.plot(q.index, q[0.5], color=c, marker=mk, **RING, label=label)
    print("E2 (a) runs per budget:", by.size().to_dict())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("SAMC steps in the second stage")
    ax.set_ylabel(r"$\max_{\mathcal{F}_k}|\hat v-v|$ (median, quartiles)")
    ax.legend(loc="lower left", handlelength=1.6, borderaxespad=0.2)
    ax.set_title("error of plain binned SAMC", loc="left", color=INK)
    panel(ax, "a")

    # (b) the minimum gap each estimate keeps, per instance
    ax = axes[1]
    cats = [("best control", "best concave\ncontrol", GREY), ("samc7 a=1", "plain\nSAMC", S1),
            ("samc7-tailK100 a=1", "SAMC with\ntail archive", S1), ("trunc-linear d=10 a=1", "best 10\nhidden", S1),
            ("trunc-linear d=100 a=1", "best 100\nhidden", S1), ("trunc-linear d=1000 a=1", "best 1000\nhidden", S1)]
    rng = np.random.default_rng(0)
    for i, (col, label, c) in enumerate(cats):
        r = (per[col] / per["exact a=1"]).dropna()
        r = r[r > 0]
        x = i + rng.uniform(-0.13, 0.13, len(r))
        ax.plot(x, r, ls="none", marker="o", ms=3.4, color=c, alpha=0.85, **RING)
        g = gmean(r)
        ax.plot([i - 0.3, i + 0.3], [g, g], color=INK, lw=1.2)
        ax.annotate(f"{g:.2f}", (i + 0.32, g), xytext=(1, 0), textcoords="offset points", va="center",
                    fontsize=6.5, color=INK)
        print(f"E2 (b) {col}: n = {len(r)}, geometric mean {g:.3f}")
    ax.axhline(1.0, color=AXIS, lw=0.8)
    ax.set_yscale("log")
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2])
    ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([c[1] for c in cats], fontsize=6.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("minimum gap / exact log-rank gap")
    ax.set_title("minimum gap kept, complete mixer (bar: geometric mean)", loc="left", color=INK)
    panel(ax, "b")
    save(fig, "fig_e2")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ E3

def fig_e3() -> None:
    tr = jsonl(RES / "e3" / "train.jsonl")
    if "tag" in tr:
        tr = tr[tr.tag.fillna("") == ""]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.2), gridspec_kw=dict(wspace=0.3))

    # (a) median P_opt against depth, SPSA on the mean loss
    ax = axes[0]
    d = tr[(tr.trainer == "spsa") & (tr.loss == "mean")]
    arms = [("std", "standard", GREY, "o"), ("logrank", r"log-rank $\hat f_1$", S1, "s"),
            ("q-pipe", "surrogate, pipe edges", S2, "^"), ("q-all", "surrogate, all pairs", S3, "D"),
            ("sqrt", "square-root control", S4, "v")]
    ends = {}
    for arm, label, c, mk in arms:
        med = d[d.arm == arm].groupby("p").p_opt.median()
        ax.plot(med.index, med.values, color=c, marker=mk, **RING, label=label)
        ends[arm] = (med.index[-1], med.values[-1])
        print(f"E3 (a) {arm}: " + ", ".join(f"p={p}: {v:.3f}" for p, v in med.items()))
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8])
    ax.set_xticklabels(["1", "2", "4", "8"])
    ax.set_yscale("log")
    ax.set_xlabel("depth $p$")
    ax.set_ylabel(r"median $P_{\rm opt}$")
    ax.set_ylim(1e-4, 1.0)
    ax.legend(loc="lower right", handlelength=1.6, borderaxespad=0.2)
    ax.set_title("trained QAOA, 14 instances, 5 seeds", loc="left", color=INK)
    panel(ax, "a")

    # (b) the trainers' loss curves at p = 8, relative to the first loss after the scan
    ax = axes[1]
    d = tr[(tr.p == 8) & (tr.loss == "mean")]
    for trainer, label, c in [("spsa", "SPSA", S5), ("sgld", "SGLD (SPSA gradients)", S6), ("cobyla", "COBYLA", S7)]:
        traces = [np.asarray(t, dtype=float) / t[0] for t in d[d.trainer == trainer].trace if len(t) > 5]
        L = min(len(t) for t in traces)
        A = np.vstack([t[:L] for t in traces])
        x = 12 + 10 * np.arange(L)
        q = np.quantile(A, [0.25, 0.5, 0.75], axis=0)
        ax.fill_between(x, q[0], q[2], color=c, alpha=0.13, lw=0)
        ax.plot(x, q[1], color=c, lw=1.3, label=f"{label} ({len(traces)} runs)")
    ax.set_xlabel("loss evaluations (1000 shots each)")
    ax.set_ylabel("loss / loss at the start")
    ax.legend(loc="upper right", handlelength=1.6, borderaxespad=0.2)
    ax.set_title("trainers at $p=8$ (median and quartiles)", loc="left", color=INK)
    panel(ax, "b")
    save(fig, "fig_e3")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ penalty

def fig_pen() -> None:
    th = pd.read_csv(RES / "thresholds" / "thresholds.csv")
    th = th[th.regime == "binding"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1), gridspec_kw=dict(wspace=0.3))

    # (a) kappa(rho*) against n
    ax = axes[0]
    for kind, label, c, mk in [("real", "real networks", S1, "o"), ("synthetic", "synthetic", S2, "s")]:
        t = th[th.kind == kind]
        ax.plot(t.n, t.kappa, ls="none", marker=mk, ms=3.6, color=c, alpha=0.9, **RING,
                label=f"{label} ({len(t)})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("junctions $n$")
    ax.set_ylabel(r"$\kappa(\rho^*)$")
    ax.legend(loc="lower left", handlelength=1.2, borderaxespad=0.2)
    ax.set_title(r"range left to $\mathcal{F}_k$ at $\rho^*$, binding", loc="left", color=INK)
    panel(ax, "a")

    # (b) trained penalty arm over the trained standard XY arm, against rho / rho*
    ax = axes[1]
    pen = jsonl(RES / "e3" / "penalty.jsonl")
    grid = ["rho*x0", "rho*x0.25", "rho*x0.5", "rho*x0.9", "rho*x1.1", "rho*x1.5", "rho*x2", "rho*x4", "rho*x8",
            "rho_det"]
    ticks = ["0", ".25", ".5", ".9", "1.1", "1.5", "2", "4", "8", r"$\rho_{\rm det}$"]
    pen = pen[(pen.loss == "mean") & pen.rho_label.isin(grid)]
    pen = pen.assign(x=pen.rho_label.map({g: i for i, g in enumerate(grid)}))
    tr = jsonl(RES / "e3" / "train.jsonl")
    std = tr[(tr.arm == "std") & (tr.trainer == "spsa") & (tr.loss == "mean")]
    std = std.groupby(["name", "p"]).p_opt.median().rename("std_p_opt")
    pen = pen.groupby(["name", "p", "x"]).p_opt.median().reset_index().join(std, on=["name", "p"])
    pen = pen.dropna(subset=["std_p_opt"])
    for p, c, mk in [(1, S3, "o"), (2, S4, "s"), (4, S5, "^")]:
        d = pen[pen.p == p]
        if d.empty:
            continue
        g = d.assign(r=d.p_opt / d.std_p_opt).groupby("x").r.agg(gmean)
        n_inst = d.name.nunique()
        ax.plot(g.index, g.values, color=c, marker=mk, **RING, label=f"$p={p}$")
        print(f"penalty (b) p={p}: {n_inst} instances; " + ", ".join(f"{ticks[x]}: {v:.3f}" for x, v in g.items()))
    ax.axvline(3.5, color=AXIS, lw=0.6)
    ax.text(3.6, 0.97, r"$\rho^*$", transform=ax.get_xaxis_transform(), fontsize=7, color=INK2, va="top")
    ax.axhline(1.0, color=AXIS, lw=0.8)
    ax.set_xticks(range(len(grid)))
    ax.set_xticklabels(ticks)
    ax.grid(axis="x", visible=False)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\rho/\rho^*$ (the grid of the experiment)")
    ax.set_ylabel(r"$P_{\rm opt}$, penalty / standard XY")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.9), handlelength=1.6, borderaxespad=0.2)
    ax.set_title(f"trained penalty QAOA, {n_inst} binding instances", loc="left", color=INK)
    panel(ax, "b")
    save(fig, "fig_pen")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ E4

def fig_e4() -> None:
    hw = jsonl(RES / "e4" / "hardware.jsonl")
    sims = [jsonl(RES / "e4" / "noisy_sim.jsonl")]
    for extra in sorted((RES / "e4").glob("noisy_sim_fake_*.jsonl")):
        sims.append(jsonl(extra))
    sim = pd.concat(sims, ignore_index=True)
    sim = sim[["name", "arm", "p", "device", "noisy_feasible_fraction", "noisy_p_opt_post"]]
    hw = hw.assign(device=hw.backend.str.replace("ibm_", "fake_", regex=False))
    d = hw.merge(sim, on=["name", "arm", "p", "device"], how="left")
    missing = d.noisy_p_opt_post.isna().sum()
    if missing:
        print(f"E4: {missing} circuits have no noisy simulation on their device's model and are left out")
    d = d.dropna(subset=["noisy_p_opt_post"])
    blocks = sorted({(int(b), be) for b, be in zip(d.block, d.backend)})
    colors = [S1, S2, S3]
    jobs = jsonl(RES / "e4" / "ibm_jobs.jsonl")
    day = {int(b): pd.Timestamp(t).strftime("%b %-d") for b, t in jobs.groupby("block").time.min().items()}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), gridspec_kw=dict(wspace=0.3))
    for ax, (hcol, scol, title, log) in zip(axes, [
            ("hw_feasible_fraction", "noisy_feasible_fraction", "fraction of shots with $|x|=k$", False),
            ("hw_p_opt_post", "noisy_p_opt_post", r"post-selected $P_{\rm opt}$", True)]):
        for (b, be), c in zip(blocks, colors):
            for fam, mk, fill in [("xy", "o", True), ("penalty", "s", False)]:
                sel = d[(d.block == b) & (d.backend == be) & ((d.arm == "penalty") == (fam == "penalty"))]
                x, y = sel[scol].to_numpy(), sel[hcol].to_numpy()
                if log:
                    x, y = np.maximum(x, 1e-4), np.maximum(y, 1e-4)
                ax.plot(x, y, ls="none", marker=mk, ms=3.6, color=c if fill else "white", markeredgecolor=c,
                        markeredgewidth=0.9 if not fill else 0.5, alpha=0.9)
        lo, hi = (1e-4, 0.6) if log else (0, 1.02)
        ax.plot([lo, hi], [lo, hi], color=AXIS, lw=0.8)
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("noisy simulation (device noise model)")
        ax.set_ylabel("device")
        ax.set_title(title, loc="left", color=INK)
    # colour names the block, the marker names the arm family, so the legend has one entry per channel value
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="none", marker="o", ms=4, color=c, label=f"{be.replace('ibm_', '').capitalize()}, "
                      f"{day[b]}") for (b, be), c in zip(blocks, colors)]
    handles += [Line2D([], [], ls="none", marker="o", ms=4, color=INK2, label="XY arms (filled)"),
                Line2D([], [], ls="none", marker="s", ms=4, color="white", markeredgecolor=INK2,
                       markeredgewidth=0.9, label="penalty arm (open)")]
    axes[0].legend(handles=handles, loc="upper left", handlelength=1.0, borderaxespad=0.2)
    panel(axes[0], "a")
    panel(axes[1], "b")
    print(f"E4: {len(d)} circuits in blocks {blocks}")
    save(fig, "fig_e4")
    plt.close(fig)


FIGS = {"e1": fig_e1, "e2": fig_e2, "e3": fig_e3, "pen": fig_pen, "e4": fig_e4}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for key in sys.argv[1:] or FIGS:
        FIGS[key]()
        print(f"wrote {OUT / ('fig_' + key + '.pdf')}")
