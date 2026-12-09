"""E4 preparation: the hardware circuits, trained in noiseless simulation and run on Aer with a fake IBM device's
noise model (proposal Section 3, E4: "Noisy simulation"; the hardware check of December 7).

    .venv/bin/python Project/Scripts/run_e4_sim.py --workers 6 [--device fake_fez] [--shots 4000]

Instances (HW_INSTANCES): six binding synthetic networks (10 and 12 junctions, k = 2 or 3) and four slack ones
(three synthetic with 10 junctions, Fourteen Pipe with 12). Arms, each at depth p = 1 and 2:

* ``std``: the cost itself as the phase layer (one controlled phase per pipe), angles trained on the mean;
* ``logrank``: the pipe-pattern surrogate of f_1 (Section 2.5), fitted on every feasible state (the SAMC limit
  at these sizes: 45 to 120 states) with the rank factor, angles trained on the mean of f_1;
* ``sqrt``: the pipe-pattern surrogate of the square-root control, angles trained on its mean;
* ``std-cvar``: the standard circuit with angles trained on CVaR_0.1 of the scaled cost;
* ``penalty``: |+>^n, C + rho (|x| - k)^2 (all pairs) and the transverse field, at the rho of its grid with the
  best noiseless P_opt.

Instances (BINDING, SLACK) are split by regime and reported separately (summarize_e4.py). ``--instances n14``
runs the two binding 14-junction instances of the December 7 gate (N14_BINDING), with ``--out noisy_sim_n14.jsonl``.

The XY arms use the trotterized ring mixer (``qaoa.RingTrotterMixer``), the circuit the hardware runs, so the
angles are trained for that circuit. Training: SPSA from the TQA scan, EVAL_BUDGET evaluations of SHOTS shots,
three seeds, the seed with the lowest exact loss kept. Each circuit is transpiled for the device (optimization
level 3, fixed seed) and simulated noiselessly (checked against the statevector model) and with the device's noise
model. Measures over all shots and after keeping only |x| = k: P_opt, the approximation ratio and the feasible
fraction (one minus the leakage out of F_k).

Rows go to Results/e4/noisy_sim.jsonl.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcqaoa import surrogate as S  # noqa: E402
from mcqaoa import transforms as T  # noqa: E402
from mcqaoa.circuits import (cost_quadratic, counts_to_probabilities, penalty_circuit, penalty_quadratic,  # noqa: E402
                             xy_circuit)
from mcqaoa.feasible import FeasibleSpace, feasible_costs  # noqa: E402
from mcqaoa.instances import DATA_DIR, load_instance  # noqa: E402
from mcqaoa.penalty import full_costs, hamming_weights, penalty_costs  # noqa: E402
from mcqaoa.qaoa import QAOA, Loss, RingTrotterMixer, TransverseFieldMixer, measures, tqa_angles  # noqa: E402
from mcqaoa.training import Budget, spsa, tqa_scan  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "Results" / "e4"
THRESHOLDS = ROOT / "Results" / "thresholds" / "thresholds.csv"
# Block 1 runs both regimes, reported separately. Slack: rho* < 0 (the generator's budget equal to the unbudgeted
# optimum's sensor count), so the penalty arm's best rho is 0 and its circuit is unconstrained QAOA on C. Binding:
# rho* > 0. The four 12-junction binding instances were added on December 7 (Project/Data/README.md).
BINDING = ("synthetic_wdn_010nodes_seed2_2cap", "synthetic_wdn_010nodes_seed4_2cap",
           "synthetic_wdn_012nodes_seed5_2cap", "synthetic_wdn_012nodes_seed11_2cap",
           "synthetic_wdn_012nodes_seed6_3cap", "synthetic_wdn_012nodes_seed8_3cap")
SLACK = ("synthetic_wdn_010nodes_seed0_2cap", "synthetic_wdn_010nodes_seed1_3cap",
         "synthetic_wdn_010nodes_seed3_3cap", "wdn_fourteen_pipe_12nodes_2cap")
HW_INSTANCES = BINDING + SLACK
# The binding 14-junction instances (k = 3), simulated once for the December 7 gate and dropped from hardware: 443
# two-qubit gates at p = 1 and 648 at p = 2 on Fez, 26 to 34% of shots left in F_k. Rows in noisy_sim_n14.jsonl.
N14_BINDING = ("wdn_nineteen_pipe_14nodes_3cap", "wdn_modified_nineteen_pipe_14nodes_3cap")
ARMS = ("std", "logrank", "sqrt", "std-cvar", "penalty")
DEPTHS = (1, 2)
EVAL_BUDGET, SHOTS, TRAIN_SEEDS = 800, 1000, 3
DTS = np.geomspace(0.1, 50.0, 12)
SPSA_SETTINGS = dict(c=0.2, step0=0.2)  # the E3 pilot's choice


def instances(names=HW_INSTANCES) -> pd.DataFrame:
    d = pd.read_csv(THRESHOLDS)
    d = d[d.name.isin(names)].copy()
    d["path"] = [str(DATA_DIR / kind / f"{name}.json") for kind, name in zip(d.kind, d.name)]
    return d.reset_index(drop=True)


def fit_on_all_states(space: FeasibleSpace, y: np.ndarray, pipes: np.ndarray) -> S.Surrogate:
    """The pipe-pattern fit on every feasible state, weights 1 + tau / (1 + rank) (the SAMC limit)."""
    rank = np.empty(space.size)
    rank[np.argsort(y, kind="stable")] = np.arange(space.size)
    w = 1.0 + S.TAU / (1.0 + rank)
    data = S.FitData(X=space.bits(), y=y, w=w / w.sum(), costs=y, regions=np.zeros(space.size, dtype=np.int64))
    return S.fit_surrogate(data, space.n, pipes, "pipe")


def xy_arm(inst, space, E, arm):
    """(quadratic for the circuit, its values on F, the loss values, eta)."""
    if arm in ("std", "std-cvar"):
        q = cost_quadratic(inst)
        return q, q.on_combos(space.combos), T.scale_to_unit(E), (0.1 if arm == "std-cvar" else None)
    target = T.multicanonical(E, 1.0) if arm == "logrank" else T.concave_power(E, 0.5)
    q = fit_on_all_states(space, target, inst.edges)
    return q, q.on_combos(space.combos), target, None


def train(circuit: QAOA, loss: Loss, p: int, tag) -> tuple[np.ndarray, float]:
    best = None
    for seed in range(TRAIN_SEEDS):
        rng = np.random.default_rng(zlib.crc32(json.dumps([*tag, seed]).encode()))
        budget = Budget(lambda th: loss.sampled(circuit.probabilities(th), SHOTS, rng), EVAL_BUDGET)
        theta0, _ = tqa_scan(budget, lambda d: tqa_angles(p, d), DTS)
        theta = spsa(budget, theta0, rng, **SPSA_SETTINGS).theta
        exact = loss.exact(circuit.probabilities(theta))
        if best is None or exact < best[1]:
            best = (theta, exact)
    return best


def shot_measures(prob_full: np.ndarray, C_full: np.ndarray, opt_full: np.ndarray, feas_full: np.ndarray) -> dict:
    """Measures over all shots and after post-selecting |x| = k."""
    m = measures(prob_full, C_full, opt_full, feas_full)
    pf = prob_full * feas_full
    post = measures(pf / pf.sum(), C_full, opt_full, feas_full) if pf.sum() > 0 else {}
    return dict(p_opt=m["p_opt"], approx_ratio=m["approx_ratio"], feasible_fraction=m["feasible_fraction"],
                p_opt_post=post.get("p_opt", float("nan")), approx_ratio_post=post.get("approx_ratio", float("nan")))


def regime_of(name: str) -> str:
    """binding (rho* > 0) or slack (rho* < 0), from Results/thresholds."""
    return str(pd.read_csv(THRESHOLDS).set_index("name").regime[name])


def circuit_from_row(path: str, row: dict):
    """Rebuild the circuit of a noisy_sim.jsonl row from its stored angles (and rho), without training.

    Returns (measured logical circuit, model distribution over {0,1}^n, C on {0,1}^n, optimal mask, feasible mask);
    the hardware runs of run_e4_hw.py use it, so they run exactly the simulated circuits."""
    inst = load_instance(path)
    n, k = inst.n, inst.k
    C_full = full_costs(inst)
    w = hamming_weights(n)
    feas = w == k
    cf = C_full[feas]
    opt = feas & (C_full <= cf.min() + 1e-9 * (cf.max() - cf.min()))
    theta = np.asarray(row["theta"], dtype=float)
    if row["arm"] == "penalty":
        f_raw = penalty_costs(C_full, w, k, row["rho"])
        model = QAOA(TransverseFieldMixer(n), T.scale_to_unit(f_raw)).probabilities(theta)
        qc = penalty_circuit(inst, row["rho"], float(f_raw.max() - f_raw.min()), theta)
    else:
        space = FeasibleSpace(n, k)
        q, qF, _, _ = xy_arm(inst, space, feasible_costs(inst, space), row["arm"])
        mixer = RingTrotterMixer(space)
        idx = np.array([sum(1 << int(i) for i in c) for c in space.combos])
        model = np.zeros(1 << n)
        model[idx] = QAOA(mixer, T.scale_to_unit(qF)).probabilities(theta)
        qc = xy_circuit(n, k, q, float(qF.max() - qF.min()), theta, mixer.scale)
    return qc, model, C_full, opt, feas


def run_one(path: str, name: str, arm: str, p: int, device: str, shots: int, rho_grid) -> dict:
    t0 = time.time()
    inst = load_instance(path)
    n, k = inst.n, inst.k
    C_full = full_costs(inst)
    w = hamming_weights(n)
    feas = w == k
    cf = C_full[feas]
    opt = feas & (C_full <= cf.min() + 1e-9 * (cf.max() - cf.min()))
    extra = {}
    if arm == "penalty":
        best = None
        for label, rho in rho_grid:
            f_raw = penalty_costs(C_full, w, k, rho)
            circuit = QAOA(TransverseFieldMixer(n), T.scale_to_unit(f_raw))
            theta, _ = train(circuit, Loss(T.scale_to_unit(f_raw)), p, (name, arm, label, p))
            p_opt = float(circuit.probabilities(theta)[opt].sum())
            if best is None or p_opt > best[0]:
                best = (p_opt, label, rho, theta, circuit, float(f_raw.max() - f_raw.min()))
        _, label, rho, theta, circuit, span = best
        model = circuit.probabilities(theta)
        qc = penalty_circuit(inst, rho, span, theta)
        extra = dict(rho_label=label, rho=rho)
    else:
        space = FeasibleSpace(n, k)
        E = feasible_costs(inst, space)
        q, qF, loss_values, eta = xy_arm(inst, space, E, arm)
        mixer = RingTrotterMixer(space)
        circuit = QAOA(mixer, T.scale_to_unit(qF))
        theta, _ = train(circuit, Loss(loss_values, eta), p, (name, arm, p))
        idx = np.array([sum(1 << int(i) for i in row) for row in space.combos])
        model = np.zeros(1 << n)
        model[idx] = circuit.probabilities(theta)
        qc = xy_circuit(n, k, q, float(qF.max() - qF.min()), theta, mixer.scale)
        extra = dict(pairs=int(len(q.pairs)))
    return dict(name=name, n=n, k=k, arm=arm, p=p, device=device, shots=shots, theta=np.asarray(theta).tolist(),
                **extra, **simulate(qc, model, C_full, opt, feas, device, shots), seconds=round(time.time() - t0, 1))


def run_rebuilt(path: str, row: dict, device: str, shots: int) -> dict:
    """A stored circuit of noisy_sim.jsonl (its trained angles, and rho) on another device's noise model, untrained,
    so a second device's hardware block has the noisy simulation of exactly the circuits it ran."""
    t0 = time.time()
    qc, model, C_full, opt, feas = circuit_from_row(path, row)
    extra = {k_: row[k_] for k_ in ("rho_label", "rho", "pairs") if k_ in row}
    return dict(name=row["name"], n=row["n"], k=row["k"], arm=row["arm"], p=row["p"], device=device, shots=shots,
                theta=row["theta"], **extra, **simulate(qc, model, C_full, opt, feas, device, shots),
                seconds=round(time.time() - t0, 1))


def simulate(qc, model, C_full, opt, feas, device: str, shots: int) -> dict:
    """Transpile a measured logical circuit for the fake device and run it noiselessly and with its noise model."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2

    n = model.size.bit_length() - 1
    backend = FakeProviderForBackendV2().backend(device)
    tqc = transpile(qc, backend=backend, optimization_level=3, seed_transpiler=7)
    ops = tqc.count_ops()
    two_q = sum(v for g, v in ops.items() if g in ("cz", "ecr", "cx", "rzz"))
    ideal = AerSimulator().run(tqc, shots=shots, seed_simulator=11).result().get_counts()
    noisy = AerSimulator.from_backend(backend).run(tqc, shots=shots, seed_simulator=13).result().get_counts()
    p_ideal, p_noisy = counts_to_probabilities(ideal, n), counts_to_probabilities(noisy, n)
    return dict(two_qubit_gates=int(two_q), depth=int(tqc.depth()),
                tvd_ideal_vs_model=float(0.5 * np.abs(p_ideal - model).sum()),
                **{f"model_{k_}": v for k_, v in shot_measures(model, C_full, opt, feas).items()},
                **{f"ideal_{k_}": v for k_, v in shot_measures(p_ideal, C_full, opt, feas).items()},
                **{f"noisy_{k_}": v for k_, v in shot_measures(p_noisy, C_full, opt, feas).items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="fake_fez")
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--instances", nargs="*", default=list(HW_INSTANCES),
                    help="instance names; 'n14' stands for N14_BINDING")
    ap.add_argument("--out", default="noisy_sim.jsonl", help="file name in Results/e4")
    ap.add_argument("--rebuild", action="store_true",
                    help="no training: rebuild the fake_fez circuits of noisy_sim.jsonl and simulate them on --device")
    args = ap.parse_args()
    names = [m for a in args.instances for m in (N14_BINDING if a == "n14" else (a,))]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_e3 import penalty_grid

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / args.out
    done = set()
    if out.exists():
        done = {(r["name"], r["arm"], r["p"], r["device"]) for r in map(json.loads, out.read_text().splitlines())}
    if args.rebuild:
        paths = {r.name: r.path for r in instances(names).itertuples()}
        rows = [r for r in map(json.loads, (RESULTS / "noisy_sim.jsonl").read_text().splitlines())
                if r["device"] == "fake_fez" and r["name"] in paths]
        tasks = [((run_rebuilt, paths[r["name"]], r, args.device, args.shots), (r["name"], r["arm"], r["p"]))
                 for r in rows if (r["name"], r["arm"], r["p"], args.device) not in done]
    else:
        tasks = [((run_one, r.path, r.name, a, p, args.device, args.shots, penalty_grid(r)), (r.name, a, p))
                 for r in instances(names).itertuples() for a in ARMS for p in DEPTHS
                 if (r.name, a, p, args.device) not in done]
    print(f"noisy simulation on {args.device}: {len(tasks)} circuits", flush=True)
    with ProcessPoolExecutor(args.workers) as ex, out.open("a") as fh:
        futures = {ex.submit(*t): label for t, label in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                fh.write(json.dumps(fut.result()) + "\n")
                fh.flush()
            except Exception as e:
                print(f"  FAILED {futures[fut]}: {e!r}", flush=True)
            if i % 10 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
