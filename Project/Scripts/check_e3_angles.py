"""Was the log-rank arm held back by its training? A check of the E3 result that the pipe-pattern surrogate beats
log-rank, the cost it approximates (Results/e3/angle_check.md).

    .venv/bin/python Project/Scripts/check_e3_angles.py [--instances ...] [--depths 4 8]

Both arms train on the same loss, the mean of f_1, so they differ only in the phase layer. Two checks:

1. The trained rows (Results/e3/train.jsonl, SPSA, mean loss): the TQA step dt the scan chose (and how often it sat
   at the top of the grid), the trained angle sizes sum |gamma_l| and sum |beta_l|, and how far training moved the
   angles from the TQA start.
2. A ceiling free of shot noise and of the 800-evaluation budget: L-BFGS-B on the exact loss from several starts
   (the best TQA step, the three best trained angles of each arm over seeds and trainers, and the other arm's best
   trained angles), on the smallest E3 instances. If log-rank's best exact loss and P_opt stay below the
   surrogate's, the gap is in the phase layer, not in the training.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_e3 as E3  # noqa: E402
from mcqaoa.qaoa import QAOA, Loss, tqa_angles  # noqa: E402

RESULTS = E3.RESULTS
ARMS = ("std", "logrank", "q-pipe")
SMALLEST = ("wdn_test_18nodes_3cap", "synthetic_wdn_020nodes_seed0_3cap", "wdn_anytown_22nodes_3cap")


def trained_rows() -> pd.DataFrame:
    d = pd.read_json(RESULTS / "train.jsonl", lines=True)
    return d[(d.tag.fillna("") == "") & (d.loss == "mean")]


def angle_table(d: pd.DataFrame) -> list[str]:
    s = d[(d.trainer == "spsa") & d.arm.isin(["std", "sqrt", "logrank", "q-pipe", "q-all"])].copy()
    top = float(E3.DTS[-1])

    def sizes(r):
        th, p = np.asarray(r.theta), r.p
        th0 = tqa_angles(p, r.dt0)
        return pd.Series(dict(gamma=np.abs(th[:p]).sum(), beta=np.abs(th[p:]).sum(),
                              move=np.linalg.norm(th - th0) / np.linalg.norm(th0)))

    s = pd.concat([s, s.apply(sizes, axis=1)], axis=1)
    g = s.groupby(["arm", "p"])
    rows = [[a, p, f"{x.dt0.median():.1f}", f"{np.isclose(x.dt0, top).mean():.0%}", f"{x.gamma.median():.1f}",
             f"{x.beta.median():.1f}", f"{x.move.median():.2f}", f"{x.start_p_opt.median():.3f}",
             f"{x.p_opt.median():.3f}"] for (a, p), x in g]
    return E3_table(["arm", "p", "TQA dt (median)", f"dt at the grid top ({top:g})", "sum |gamma| (median)",
                     "sum |beta|", "move from TQA start (relative)", "P_opt at the TQA start", "P_opt trained"], rows)


def E3_table(header, rows) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(c) for c in row) + " |" for row in rows] + [""]


def ceiling(path: str, name: str, p: int, d: pd.DataFrame, maxiter: int) -> list[dict]:
    _, _, E, opt = E3.enumerated(path)
    best_trained = {a: d[(d.name == name) & (d.arm == a) & (d.p == p)].nsmallest(3, "loss_mean") for a in ARMS}
    out = []
    for arm in ARMS:
        phase, loss_values = E3.arm_values(path, name, arm)
        circuit = QAOA(E3.mixer(path), phase)
        loss = Loss(loss_values)

        def f(th):
            return loss.exact(circuit.probabilities(th))

        scan = [(f(tqa_angles(p, dt)), dt) for dt in E3.DTS]
        starts = {"tqa": tqa_angles(p, min(scan)[1])}
        for i, r in enumerate(best_trained[arm].itertuples()):
            starts[f"trained{i}"] = np.asarray(r.theta)
        for other in ARMS:
            if other != arm and len(best_trained[other]):
                starts[f"from_{other}"] = np.asarray(best_trained[other].theta.iloc[0])
        for label, th0 in starts.items():
            t0 = time.time()
            res = minimize(f, th0, method="L-BFGS-B", options=dict(maxiter=maxiter))
            prob = circuit.probabilities(res.x)
            out.append(dict(name=name, arm=arm, p=p, start=label, loss_start=float(f(th0)), loss=float(res.fun),
                            p_opt=float(prob[opt].sum()), p_opt_start=float(circuit.probabilities(th0)[opt].sum()),
                            nfev=int(res.nfev), theta=res.x.tolist(), seconds=round(time.time() - t0, 1)))
            print(f"  {name} {arm} p={p} {label}: loss {out[-1]['loss_start']:.4f} -> {res.fun:.4f}, "
                  f"P_opt {out[-1]['p_opt_start']:.3f} -> {out[-1]['p_opt']:.3f} ({res.nfev} evaluations)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--instances", nargs="*", default=list(SMALLEST))
    ap.add_argument("--depths", nargs="*", type=int, default=[4, 8])
    ap.add_argument("--maxiter", type=int, default=300)
    args = ap.parse_args()
    d = trained_rows()
    inst = E3.e3_instances(args.instances)
    rows_path = RESULTS / "angle_check.jsonl"
    rows = []
    for r in inst.itertuples():
        for p in args.depths:
            rows += ceiling(r.path, r.name, p, d, args.maxiter)
    rows_path.write_text("".join(json.dumps(x) + "\n" for x in rows))

    c = pd.DataFrame(rows)
    best = c.loc[c.groupby(["name", "arm", "p"]).loss.idxmin()].set_index(["name", "p", "arm"])
    trained = d[d.name.isin(c.name.unique()) & d.arm.isin(ARMS) & d.p.isin(args.depths)]
    tr = trained.groupby(["name", "p", "arm"]).agg(loss=("loss_mean", "min"), p_opt=("p_opt", "max"))
    lines = ["# Was log-rank held back by its training? (E3)", "", __doc__.split("\n\n", 2)[2].strip(), "",
             "## 1. Trained angles (SPSA, mean loss, all 14 instances, medians)", ""] + angle_table(d)
    lines += ["## 2. Exact-loss ceiling (L-BFGS-B, no shot noise, best of the starts)", "",
              "Loss is the mean of the arm's training loss (f_1 for log-rank and the surrogate, the scaled cost for "
              "std, so std's loss is not comparable to the others'). Trained: the best of the 15 trained runs (5 "
              "seeds, 3 trainers).", ""]
    rows = []
    for (name, p, arm), x in best.iterrows():
        t = tr.loc[(name, p, arm)] if (name, p, arm) in tr.index else None
        rows.append([name.replace("synthetic_wdn_", "syn_"), p, arm, f"{t.loss:.4f}" if t is not None else "-",
                     f"{x.loss:.4f}", f"{t.p_opt:.3f}" if t is not None else "-", f"{x.p_opt:.3f}", x.start])
    lines += E3_table(["instance", "p", "arm", "loss trained", "loss ceiling", "P_opt trained (best)",
                       "P_opt at the ceiling", "best start"], rows)
    (RESULTS / "angle_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
