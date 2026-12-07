"""E1: the mechanism on exactly reducible mean-field models, in the experimental normalization (proposal Section 3).

    .venv/bin/python Project/Scripts/run_e1.py                  # writes Results/e1/
    .venv/bin/python Project/Scripts/run_e1.py --summary-only   # rebuilds the tables from Results/e1/gaps.csv

* Gap scaling for the standard cost and f_alpha (alpha = 1, 0.5, 0.3) on the p = 3 p-spin model (N + 1 Dicke
  states) and the planted k-subset with the XY mixer at k = n/4 and n/2 (k + 1 overlap classes), sizes to 4096.
* Where the alpha = 1 minimum sits against the predicted s* = 0.409, and the ground-state magnetization against
  m*(s) = tanh u*.
* The design rule (local instability before the endpoint crossing) and the exact classical criterion (does the
  global minimizer jump across a barrier?), against the quantum gap's scaling.

Gaps below 1e-7 are flagged unresolved: a first-order avoided crossing is narrower than the ~1e-8 resolution in s
of the bounded search (double precision), so the value found there is a ceiling, not the gap.
"""

from __future__ import annotations

import os

# one BLAS thread per worker process; set before numpy loads, or each worker starts a full thread pool
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcqaoa import meanfield as MF  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "Results" / "e1"
SIZES = (32, 64, 128, 256, 512, 1024, 2048, 4096)
TRANSFORMS = {"std": None, "a=1": 1.0, "a=0.5": 0.5, "a=0.3": 0.3}
MODELS = {"pspin": lambda N: MF.pspin(N, 3), "planted-n/4": lambda n: MF.planted(n, n // 4, 3),
          "planted-n/2": lambda n: MF.planted(n, n // 2, 3)}
RESOLUTION = 1e-7


def one(args):
    model_name, size, t = args
    t0 = time.time()
    model = MODELS[model_name](size)
    f = MF.transformed(model, TRANSFORMS[t])
    r = MF.minimum_gap(model, f)
    return dict(model=model_name, size=size, transform=t, gap=r.gap, s=r.s, resolved=r.gap > RESOLUTION,
                coordinate_at_end=MF.ground_coordinate(model, f, 0.999), seconds=round(time.time() - t0, 2))


def scaling_fit(g: pd.DataFrame) -> dict:
    """Least squares of log gap on size (exponential) and on log size (power law), over the resolved gaps of the
    four largest sizes with a resolved gap."""
    g = g[g.resolved].sort_values("size").tail(4)
    if len(g) < 3:
        return dict(points=len(g), exp_rate=np.nan, power=np.nan, better="unresolved")
    y = np.log(g.gap.to_numpy())
    out = {}
    for name, x in (("exp", g["size"].to_numpy(float)), ("power", np.log(g["size"].to_numpy(float)))):
        A = np.column_stack([np.ones_like(x), x])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        out[name] = (coef[1], float(np.sum((y - A @ coef) ** 2)))
    return dict(points=len(g), exp_rate=-out["exp"][0], power=-out["power"][0],
                better="exponential" if out["exp"][1] < out["power"][1] else "power law")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    if "--summary-only" in sys.argv:  # rebuild the tables from the saved gaps
        gaps = pd.read_csv(RESULTS / "gaps.csv")
    else:
        tasks = [(m, n, t) for m in MODELS for n in SIZES for t in TRANSFORMS]
        with ProcessPoolExecutor(3) as ex:
            rows = list(ex.map(one, tasks))
        gaps = pd.DataFrame(rows)
        gaps.to_csv(RESULTS / "gaps.csv", index=False)

    # where the alpha = 1 minimum sits, and the magnetization curve at the largest size
    p = gaps[(gaps.model == "pspin") & (gaps["transform"] == "a=1")][["size", "s", "gap"]]
    p.assign(s_star=MF.s_star(1.0)).to_csv(RESULTS / "pspin_s_min.csv", index=False)
    model = MF.pspin(SIZES[-1], 3)
    f = MF.transformed(model, 1.0)
    ss = np.linspace(0.01, 0.99, 197)
    pd.DataFrame(dict(s=ss, m_quantum=[MF.ground_coordinate(model, f, s) for s in ss],
                      m_predicted=[MF.predicted_magnetization(s) for s in ss])).to_csv(
        RESULTS / "pspin_magnetization.csv", index=False)

    # the design rule, the classical path and the quantum verdict
    design = []
    for m in MODELS:
        for t, alpha in TRANSFORMS.items():
            L = MF.pspin_landscape(3, alpha) if m == "pspin" else \
                MF.planted_landscape(4096, 4096 // (4 if m.endswith("4") else 2), 3, alpha)
            rule, path = MF.design_rule(L), MF.classical_path(L)
            fit = scaling_fit(gaps[(gaps.model == m) & (gaps["transform"] == t)])
            design.append(dict(model=m, transform=t, s_loc=rule.s_loc, s_cross=rule.s_cross,
                               rule_continuous=rule.continuous, path_first_order=path.first_order,
                               s_jump=path.s_jump if path.first_order else np.nan, barrier=path.barrier, **fit))
    design = pd.DataFrame(design)
    design.to_csv(RESULTS / "design.csv", index=False)
    write_summary(gaps, design, p)


def write_summary(gaps: pd.DataFrame, design: pd.DataFrame, p: pd.DataFrame) -> None:
    lines = ["# E1: the mechanism on mean-field models (experimental normalization, w = 1)", "",
             "Minimum gap of H(s) = (1 - s) H_M + s f, with f in [0, 1] and mixer ground energy -1. "
             "Entries below 1e-7 are ceilings at the search's resolution in s (marked <=1e-7).", ""]
    for m in MODELS:
        g = gaps[gaps.model == m].pivot(index="size", columns="transform", values="gap")[list(TRANSFORMS)]
        lines += [f"## {m}", "", "| size | " + " | ".join(TRANSFORMS) + " |", "|---" * (len(TRANSFORMS) + 1) + "|"]
        for n, row in g.iterrows():
            lines.append(f"| {n} | " + " | ".join(f"{v:.2e}" if v > RESOLUTION else "<=1e-7" for v in row) + " |")
        lines.append("")
    lines += ["## alpha = 1 on the p-spin model: where the minimum gap sits", "",
              "| N | s_min | s* |", "|---|---|---|"]
    lines += [f"| {r.size} | {r.s:.4f} | {MF.s_star(1.0):.4f} |" for r in p.itertuples()]
    lines += ["", "## Design rule, classical path and the quantum gap", "",
              "| model | transform | s_loc | s_cross | rule says continuous | classical jump (barrier) | "
              "gap scaling (largest sizes) |", "|---|---|---|---|---|---|---|"]
    for r in design.itertuples():
        jump = f"yes at s = {r.s_jump:.3f} ({r.barrier:.1e})" if r.path_first_order else "no"
        lines.append(f"| {r.model} | {r.transform} | {r.s_loc:.3f} | {r.s_cross:.3f} | {r.rule_continuous} | {jump} | "
                     f"{r.better} (exp rate {r.exp_rate:.3g}, power {r.power:.3g}) |")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
