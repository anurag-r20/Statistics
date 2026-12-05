"""Figures for the SECQUOIA deck on the project proposal (Project/Proposal, revision of December 5, 2026).

Every number comes from the committed pilot code and results: the mean-field gaps are recomputed with
Project/Scripts/pilot/dos_alpha.py, and the water-network gaps are read from Project/Results/pilot. House style
from secquoia-deck: Roboto, the SECQUOIA data colours, type of 12.5-14 pt at the native figure size
(8.38 x 4.42 in for "Picture with Caption", 12.53 x 4.02 in for "Full-Bleed Figure").

    .venv/bin/python Project/Slides/make_proposal_figures.py
"""

from __future__ import annotations

import os
import re
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUT = HERE / "figures"
DECK = Path(os.environ.get("SECQUOIA_DECK", PROJECT.parents[1] / "secquoia-deck"))
sys.path.insert(0, str(PROJECT / "Scripts" / "pilot"))

PIC = (8.38, 4.42)
WIDE = (12.53, 4.02)
AGED, BLACK, SKY, INDIGO, ORANGE, WINE = "#8E6F3E", "#000000", "#56B4E9", "#3B4CC0", "#E69F00", "#7A1F3D"
INK, MUTED = "#1A1A1A", "#5B5B5B"


def style() -> None:
    fonts = DECK / "output" / "angle_setting" / "fonts"
    family = "DejaVu Sans"
    for name in ("Roboto-Regular.ttf", "Roboto-Bold.ttf"):
        if (fonts / name).exists():
            font_manager.fontManager.addfont(str(fonts / name))
            family = "Roboto"
    if family != "Roboto":
        warnings.warn(f"Roboto not found under {fonts}; using {family}")
    plt.rcParams.update({
        "font.family": family, "mathtext.fontset": "dejavusans", "font.size": 14,
        "axes.titlesize": 14, "axes.titleweight": "bold", "axes.labelsize": 14,
        "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12.5,
        "lines.linewidth": 2.2, "lines.markersize": 7, "savefig.bbox": None,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    })  # fmt: skip


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=250)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ------------------------------------------------------------------ the transform
def fig_transform() -> None:
    v = np.linspace(0, 1, 801)
    fig, ax = plt.subplots(figsize=PIC, layout="constrained")
    for a, col, ls in ((0.3, ORANGE, "-"), (1.0, AGED, "-"), (3.0, INDIGO, "-"), (12.0, SKY, "-")):
        ax.plot(v, 1 - (1 - v) ** a, color=col, ls=ls, label=f"α = {a:g}")
    ax.plot([0, 0, 1], [0, 1, 1], color=BLACK, ls=":", lw=1.8, label=r"$\alpha\to\infty$: threshold at the optimum")
    ax.set_xlabel("normalized log-rank  v = log G(C(x)) / log |Fₖ|   (0 = best, 1 = worst)")
    ax.set_ylabel(r"transformed cost  $f_\alpha$")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    save(fig, "transform")


# ------------------------------------------------------------------ the mechanism (semiclassical p = 3 spin)
def entropy_fraction(m):
    """log G / log|F| for the p-spin at magnetization m >= 0 (binary entropy / ln 2); 1 for m < 0."""
    p = np.clip((1 + m) / 2, 1e-12, 1 - 1e-12)
    h = -(p * np.log(p) + (1 - p) * np.log(1 - p)) / np.log(2)
    return np.where(m >= 0, h, 1.0)


def fig_mechanism() -> None:
    m = np.linspace(-0.999, 0.999, 4001)
    mix = -np.sqrt(1 - m ** 2)
    standard = (1 - m ** 3) / 2  # cost -N m^3 scaled to [0, 1] per spin (w = 1)
    logrank = entropy_fraction(m)  # alpha = 1, w = 1

    def energy(s, f):
        e = (1 - s) * mix + s * f
        return e - e[np.argmin(np.abs(m))]

    # first-order point of the standard cost: the two minima are level
    grid = np.linspace(0.3, 0.9, 6001)
    gaps = [energy(s, standard)[m > 0.5].min() for s in grid]
    s_c = grid[int(np.argmin(np.abs(gaps)))]
    s_star = 1 / (1 + 1 / np.log(2))
    fig, axes = plt.subplots(1, 2, figsize=WIDE, layout="constrained", sharey=False)
    for ax, f, ss, title in (
        (axes[0], standard, (s_c - 0.08, s_c, s_c + 0.08), f"Standard cost: the minimum jumps at s ≈ {s_c:.2f}"),
        (axes[1], logrank, (s_star - 0.05, s_star + 0.05, s_star + 0.15),
         f"Log-rank transform: it moves continuously from s* ≈ {s_star:.3f}"),
    ):
        for s, col in zip(ss, (SKY, AGED, WINE)):
            e = energy(s, f)
            ax.plot(m, e, color=col, label=f"s = {s:.2f}")
            k = int(np.argmin(e))
            ax.plot(m[k], e[k], "o", color=col, ms=7)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("magnetization m")
        ax.set_xlim(-1, 1)
        ax.legend(loc="lower left")
    axes[0].set_ylabel("energy per spin, relative to m = 0")
    axes[0].set_ylim(-0.25, 0.25)
    axes[1].set_ylim(-0.32, 0.12)
    save(fig, "mechanism")


# ------------------------------------------------------------------ mean-field pilot gaps
def fig_meanfield() -> None:
    from dos_alpha import f_alpha, min_gap
    from dos_transform_gap import planted_model, pspin_model

    arms = ((None, "standard", BLACK, "s"), (1.0, "α = 1", AGED, "o"), (0.3, "α = 0.3", ORANGE, "^"))
    fig, axes = plt.subplots(1, 2, figsize=WIDE, layout="constrained")
    for ax, sizes, build, title, xlabel, open_last in (
        (axes[0], (32, 64, 128, 256), lambda n: pspin_model(n, 3), "p = 3 spin model, transverse field", "spins N",
         False),
        (axes[1], (32, 64, 128, 256, 512), lambda n: planted_model(n, n // 4, 3),
         "Planted k-subset, XY mixer, k = n/4", "variables n", True),
    ):
        for a, label, col, mk in arms:
            gaps = []
            for n in sizes:
                E, lg, dm, off = build(n)
                gaps.append(min_gap(f_alpha(E, lg, a), dm, off)[0])
            gaps = np.array(gaps)
            ax.plot(sizes, gaps, marker=mk, color=col, label=label)
            # As in the proposal's table, the largest planted instance is at the resolution of the gap search for
            # the standard cost and alpha = 1: shown as open markers.
            if open_last and a != 0.3:
                ax.plot(sizes[-1:], gaps[-1:], marker=mk, ls="none", color="white", mec=col, mew=1.8, ms=8)
            print(title, label, ["%.2e" % g for g in gaps])
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(sizes, [str(n) for n in sizes])
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
        ax.legend(loc="lower left")
    axes[0].set_ylabel("minimum annealing gap")
    from matplotlib.lines import Line2D

    handles, labels = axes[1].get_legend_handles_labels()
    handles.append(Line2D([], [], ls="none", marker="o", color="white", mec=MUTED, mew=1.8, ms=8))
    labels.append("open: at the gap-search resolution")
    axes[1].legend(handles, labels, loc="lower left")
    save(fig, "meanfield")


# ------------------------------------------------------------------ water networks
LINE = re.compile(r"(\S+): ([0-9.e+-]+)@s=")


def parse(path: Path):
    """{instance: {mixer: {transform: gap}}} from wdn_gap_pilot.py output."""
    out, name = {}, None
    for line in path.read_text().splitlines():
        if line and not line.startswith(" "):
            name = line.split(":")[0].replace(".json", "")
            out[name] = {}
        elif line.strip().startswith(("complete-XY", "pipe-XY")):
            mixer = line.split()[0]
            out[name][mixer] = {k: float(v) for k, v in LINE.findall(line)}
    return out


def fig_networks() -> None:
    real = parse(PROJECT / "Results" / "pilot" / "wdn_gap_pilot_run2.txt")
    sweep = parse(PROJECT / "Results" / "pilot" / "sweep" / "ALL.txt")
    nice = {"wdn_nineteen_pipe_14nodes_7cap": "Nineteen\nPipe", "wdn_test_18nodes_6cap": "Test",
            "wdn_new_york_tunnel_20nodes_4cap": "New York\nTunnel", "wdn_anytown_22nodes_3cap": "Anytown",
            "wdn_apulia_24nodes_5cap": "Apulia", "wdn_jilin_28nodes_4cap": "Jilin", "wdn_hanoi_32nodes_4cap": "Hanoi"}
    order = list(nice)
    fig, axes = plt.subplots(1, 2, figsize=WIDE, layout="constrained", gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    x = np.arange(len(order))
    vals = {
        "standard": [real[k]["complete-XY"]["std"] for k in order],
        "best concave control (knows the optimum)": [max(real[k]["complete-XY"]["pow.5"],
                                                         real[k]["complete-XY"].get("pow.25", 0)) for k in order],
        "log-rank, α = 1": [real[k]["complete-XY"]["a=1"] for k in order],
    }
    for i, ((label, v), col) in enumerate(zip(vals.items(), (BLACK, SKY, AGED))):
        ax.bar(x + (i - 1) * 0.27, v, width=0.25, color=col, label=label, edgecolor="white", linewidth=0.5)
    ax.set_yscale("log")
    ax.set_xticks(x, [nice[k] for k in order])
    ax.set_ylabel("minimum gap (complete-graph XY)")
    ax.set_title("Seven real networks, exact density of states", loc="left")
    ax.legend(loc="upper left", fontsize=12)
    ax.set_ylim(1e-3, 0.5)

    ax = axes[1]
    sizes = sorted({int(re.search(r"_(\d+)nodes", k).group(1)) for k in sweep})
    for key, label, col, mk in (("std", "over the standard cost", AGED, "o"),
                                ("pow.5", "over the square-root control", INDIGO, "s")):
        means = []
        for n in sizes:
            r = [sweep[k]["complete-XY"]["a=1"] / sweep[k]["complete-XY"][key] for k in sweep if f"_{n:03d}nodes" in k]
            ax.scatter([n] * len(r), r, color=col, alpha=0.35, s=22)
            means.append(float(np.exp(np.mean(np.log(r)))))
        ax.plot(sizes, means, marker=mk, color=col, label=label)
        print(label, ["%.2f" % g for g in means])
    ax.set_yscale("log")
    ax.axhline(1, color=MUTED, lw=0.8)
    ax.set_xticks(sizes)
    ax.set_xlabel("junctions (synthetic networks)")
    ax.set_ylabel("gap gain of α = 1 (×)")
    ax.set_title("Size sweep, 20 synthetic networks", loc="left")
    ax.legend(loc="upper left", fontsize=12)
    save(fig, "networks")


if __name__ == "__main__":
    style()
    fig_transform()
    fig_mechanism()
    fig_meanfield()
    fig_networks()
