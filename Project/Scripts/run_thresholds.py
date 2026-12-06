"""Penalty thresholds for every instance (proposal Section 2.9, experiment E2).

For each instance: the exact threshold rho* (pruned search over cardinalities with Gurobi), the worst-case bound
rho_det, and kappa at rho = max(rho*, 0). C*_k is the stored Gurobi optimum when the stored solution uses exactly
k sensors (it is then optimal on F_k too), and is solved otherwise. Instances with at most ENUM_MAX junctions are
also enumerated, and the enumerated rho* and kappa are written beside the Gurobi ones as a check.

Each instance gets a regime (penalty.threshold_regime), with rho* measured against the feasible cost range:
  binding  rho* > 0: an infeasible placement beats the best feasible one, so the penalty must exceed rho*;
  tied     rho* = 0 up to rounding: an infeasible placement ties the best feasible one, so any rho > 0 works;
  slack    rho* < 0: the unconstrained optimum already uses exactly k sensors, so rho = 0 already works.
A grid in rho / rho* is meaningful only for binding instances; rho_det / rho* is reported only for them.

    .venv/bin/python Project/Scripts/run_thresholds.py                    # all 190 instances
    .venv/bin/python Project/Scripts/run_thresholds.py --kind real --max-n 100

Writes Project/Results/thresholds/thresholds.csv (one row per instance, appended as it goes) and
thresholds.jsonl (the same plus C*_m for every m evaluated and the solver statistics). Rows already present are
skipped, so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mcqaoa import penalty as P  # noqa: E402
from mcqaoa.exact import solve  # noqa: E402
from mcqaoa.instances import instance_paths, load_instance  # noqa: E402

OUT_DIR = HERE.parent / "Results" / "thresholds"
ENUM_MAX = 22
FIELDS = ["kind", "name", "network", "n", "k", "log10_states", "rho_star", "m_star", "regime", "rho_det",
          "rho_det_over_rho_star", "kappa", "C_k", "lower_bound", "feasible_max", "penalty_max", "max_distance",
          "n_solves", "all_optimal", "max_gap", "seconds", "enum_rho_star", "enum_kappa"]


def run_one(path: Path, time_limit: float, threads: int) -> tuple[dict, dict]:
    t0 = time.time()
    inst = load_instance(path)
    stats = []

    def gsolve(**kw):
        r = solve(inst, time_limit=time_limit, threads=threads, **kw)
        stats.append({**{k: v for k, v in kw.items()}, "value": r.value, "bound": r.bound, "optimal": r.optimal,
                      "gap": r.gap, "runtime": r.runtime})
        return r

    if inst.optimal_solution is not None and len(inst.optimal_solution) == inst.k and inst.optimum is not None:
        c_k = inst.optimum
    else:
        c_k = gsolve(cardinality=inst.k).value
    lower = gsolve().bound
    th = P.pruned_threshold(lambda m: gsolve(cardinality=m).value, inst.n, inst.k, c_k, lower)
    rho_eff = max(th.rho_star, 0.0)
    f_max = gsolve(cardinality=inst.k, maximize=True).value
    p_max = gsolve(maximize=True, rho=rho_eff).value
    kap = P.kappa(f_max, c_k, p_max, c_k)
    regime = P.threshold_regime(th.rho_star, f_max - c_k)
    row = {
        "kind": path.parent.name, "name": inst.name, "network": inst.network, "n": inst.n, "k": inst.k,
        "log10_states": round(math.log10(math.comb(inst.n, inst.k)), 3), "rho_star": th.rho_star,
        "m_star": th.m_star, "regime": regime, "rho_det": P.worst_case_threshold(inst),
        "rho_det_over_rho_star": P.worst_case_threshold(inst) / th.rho_star if regime == "binding" else "",
        "kappa": kap, "C_k": c_k, "lower_bound": lower, "feasible_max": f_max, "penalty_max": p_max,
        "max_distance": th.max_distance, "n_solves": len(stats), "all_optimal": all(s["optimal"] for s in stats),
        "max_gap": max(s["gap"] for s in stats), "enum_rho_star": "", "enum_kappa": "",
    }
    if inst.n <= ENUM_MAX:
        C = P.full_costs(inst)
        w = P.hamming_weights(inst.n)
        rs, _ = P.exact_threshold(P.cardinality_minima(C, w, inst.n), inst.k)
        row["enum_rho_star"] = rs
        row["enum_kappa"] = P.kappa_full(C, w, inst.k, max(rs, 0.0))
    row["seconds"] = round(time.time() - t0, 2)
    detail = {**row, "minima": {str(m): v for m, v in sorted(th.minima.items())}, "solves": stats}
    return row, detail


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kind", default="all", choices=["all", "real", "synthetic"])
    ap.add_argument("--max-n", type=int, default=10**6)
    ap.add_argument("--time-limit", type=float, default=300.0, help="seconds per Gurobi solve")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path, jsonl_path = args.out / "thresholds.csv", args.out / "thresholds.jsonl"
    done = set()
    if csv_path.exists():
        with csv_path.open() as fh:
            done = {r["name"] for r in csv.DictReader(fh)}
    paths = [p for p in instance_paths(args.kind) if p.stem not in done]
    paths = [p for p in paths if load_instance(p).n <= args.max_n]
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="") as fc, jsonl_path.open("a") as fj:
        writer = csv.DictWriter(fc, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for idx, path in enumerate(paths, 1):
            row, detail = run_one(path, args.time_limit, args.threads)
            writer.writerow(row)
            fc.flush()
            fj.write(json.dumps(detail) + "\n")
            fj.flush()
            print(f"[{idx}/{len(paths)}] {row['name']}: rho*={row['rho_star']:.4g} (m={row['m_star']}) "
                  f"rho_det={row['rho_det']:.4g} kappa={row['kappa']:.3g} solves={row['n_solves']} "
                  f"optimal={row['all_optimal']} {row['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
