"""E4 hardware block: the noisy-simulation circuits on an IBM device (proposal Section 3, E4: "Design").

    .venv/bin/python Project/Scripts/run_e4_hw.py plan [--backend fake_fez | ibm_fez --account open] [--budget 540]
    .venv/bin/python Project/Scripts/run_e4_hw.py submit --backend ibm_fez --account open --block 1 --confirm
    .venv/bin/python Project/Scripts/run_e4_hw.py fetch --account open --block 1
    .venv/bin/python Project/Scripts/run_e4_hw.py submit --backend fake_fez --local --instances <name> --shots 500

Each circuit is rebuilt from its row in Results/e4/noisy_sim.jsonl (trained angles, and rho for the penalty arm) by
run_e4_sim.circuit_from_row, and checked against the row's model P_opt, so the device runs exactly the circuits of
the noisy simulation. ``plan`` transpiles them (optimization level 3, seed 7), counts two-qubit gates, estimates QPU
time as shots x (repetition delay + circuit duration) plus a per-job overhead, and applies the fallback order of
December 7 to a time budget: all six binding instances with every arm at both depths first; slack instances are
dropped first (four, then two, then none); only then do the two added arms run at depth 1 alone.

``submit`` sends one job per instance, holding that instance's circuits in a random order fixed by the instance name,
inside one batch (the Open Plan has no sessions), plus one M3 readout calibration of every physical qubit measured
in the block. It needs --confirm: QPU minutes are scarce. Every job is logged to Results/e4/ibm_jobs.jsonl.
``fetch`` reads the finished jobs and writes Results/e4/hardware.jsonl: P_opt, the approximation ratio and the
feasible fraction, over all shots and after keeping |x| = k, raw and with M3 readout mitigation. With --local the
same path runs on the fake backend in Aer (qiskit-ibm-runtime local mode) and writes\nResults/e4/hardware_local.jsonl.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import datetime
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_e4_sim as E4  # noqa: E402
from mcqaoa.circuits import counts_to_probabilities  # noqa: E402

RESULTS = E4.RESULTS
JOBS = RESULTS / "ibm_jobs.jsonl"
HARDWARE = RESULTS / "hardware.jsonl"
LOCAL = RESULTS / "hardware_local.jsonl"  # --local rows (Aer on the fake backend), never mixed with hardware rows
CORE_ARMS = ("std", "logrank", "sqrt")
ADDED_ARMS = ("std-cvar", "penalty")
SHOTS = 4000
JOB_OVERHEAD = 5.0  # seconds a job, a guess until the first job's usage is read


def block_rows(names) -> pd.DataFrame:
    d = pd.read_json(RESULTS / "noisy_sim.jsonl", lines=True)
    d = d[(d.device == "fake_fez") & d.name.isin(names)]
    missing = {(n, a, p) for n in names for a in E4.ARMS for p in E4.DEPTHS} - set(zip(d.name, d.arm, d.p))
    if missing:
        raise SystemExit(f"no noisy_sim row for {sorted(missing)[:5]} ... ({len(missing)} missing)")
    paths = E4.instances(tuple(names)).set_index("name").path
    return d.assign(path=d.name.map(paths)).reset_index(drop=True)


def get_backend(name: str, account: str | None):
    if name.startswith("fake_"):
        from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2
        return FakeProviderForBackendV2().backend(name), None
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService(name=account)
    return service.backend(name), service


def rep_delay(backend) -> float:
    for get in (lambda b: b.default_rep_delay, lambda b: b.configuration().default_rep_delay):
        try:
            v = float(get(backend))
            return v * 1e-6 if v > 1e-2 else v  # some report microseconds
        except Exception:
            pass
    return 250e-6


def transpiled(rows: pd.DataFrame, backend) -> list[dict]:
    """Rebuild, check and transpile every circuit of rows."""
    from qiskit import transpile

    out = []
    for r in rows.itertuples():
        qc, model, C, opt, feas = E4.circuit_from_row(r.path, r._asdict())
        if abs(model[opt].sum() - r.model_p_opt) > 1e-9:
            raise SystemExit(f"rebuilt circuit of {r.name} {r.arm} p={r.p} disagrees with its row")
        tqc = transpile(qc, backend=backend, optimization_level=3, seed_transpiler=7)
        two_q = sum(v for g, v in tqc.count_ops().items() if g in ("cz", "ecr", "cx", "rzz"))
        try:
            duration = float(tqc.estimate_duration(backend.target, unit="s"))
        except Exception:
            duration = tqc.depth() * 100e-9
        out.append(dict(name=r.name, arm=r.arm, p=int(r.p), n=int(r.n), regime=E4.regime_of(r.name), tqc=tqc,
                        two_qubit_gates=int(two_q), depth=int(tqc.depth()), duration=duration,
                        model_p_opt=float(r.model_p_opt), noisy_p_opt_post=float(r.noisy_p_opt_post)))
    return out


def seconds(circuits: list[dict], shots: int, delay: float) -> float:
    jobs = len({c["name"] for c in circuits})
    return sum(shots * (delay + c["duration"]) for c in circuits) + JOB_OVERHEAD * jobs


def choose(circuits: list[dict], budget: float, shots: int, delay: float) -> tuple[list[dict], str]:
    """The December 7 fallback order: slack instances go first, then the added arms' depth 2."""
    slack = [n for n in E4.SLACK if any(c["name"] == n for c in circuits)]
    for keep in (4, 2, 0):
        names = set(E4.BINDING) | set(slack[:keep])
        pick = [c for c in circuits if c["name"] in names]
        if seconds(pick, shots, delay) <= budget:
            return pick, f"{len(E4.BINDING)} binding and {min(keep, len(slack))} slack instances, every arm at p = 1, 2"
    pick = [c for c in circuits if c["name"] in E4.BINDING and (c["arm"] in CORE_ARMS or c["p"] == 1)]
    if seconds(pick, shots, delay) <= budget:
        return pick, "binding instances only; the added arms at p = 1 alone"
    return pick, "DOES NOT FIT even binding-only with the added arms at p = 1: run two blocks or fewer shots"


def job_order(name: str, n_circuits: int) -> np.ndarray:
    return np.random.default_rng(zlib.crc32(name.encode())).permutation(n_circuits)


def plan(args) -> None:
    backend, _ = get_backend(args.backend, args.account)
    circuits = transpiled(block_rows(E4.HW_INSTANCES), backend)
    delay = rep_delay(backend)
    pick, rule = choose(circuits, args.budget, args.shots, delay)
    lines = [f"# Hardware block plan on {backend.name} ({datetime.date.today()})", "",
             f"{len(circuits)} circuits rebuilt from Results/e4/noisy_sim.jsonl and checked against the model. "
             f"Repetition delay {delay * 1e6:.0f} us, {args.shots} shots, {JOB_OVERHEAD:g} s overhead a job "
             f"(an assumption until the first job's usage).", "",
             f"Whole block: {len(circuits)} circuits, about {seconds(circuits, args.shots, delay):.0f} QPU seconds.",
             f"Budget {args.budget:g} s: {rule}; {len(pick)} circuits, about "
             f"{seconds(pick, args.shots, delay):.0f} s.", "",
             "| instance | regime | n | arm | p | two-qubit gates | depth | duration (us) | noisy-sim P_opt post |",
             "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {c['name'].replace('synthetic_wdn_', 'syn_')} | {c['regime']} | {c['n']} | {c['arm']} | {c['p']} | "
              f"{c['two_qubit_gates']} | {c['depth']} | {c['duration'] * 1e6:.1f} | {c['noisy_p_opt_post']:.3f} |"
              for c in sorted(circuits, key=lambda c: (c["regime"], c["name"], c["arm"], c["p"]))]
    (RESULTS / f"hw_plan_{backend.name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:7]))


def measured_qubits(tqc) -> list[int]:
    """Physical qubit measured into each classical bit, in clbit order."""
    out = [None] * tqc.num_clbits
    for inst in tqc.data:
        if inst.operation.name == "measure":
            out[tqc.find_bit(inst.clbits[0]).index] = tqc.find_bit(inst.qubits[0]).index
    return out


def submit(args) -> None:
    if not (args.confirm or args.local):
        raise SystemExit("submit spends QPU minutes: state the plan to the user, then pass --confirm")
    backend, _ = get_backend(args.backend, args.account)
    names = args.instances or list(E4.HW_INSTANCES)
    circuits = transpiled(block_rows(names), backend)
    if args.only_binding_p1_added:
        circuits = [c for c in circuits if c["arm"] in CORE_ARMS or c["p"] == 1]
    from qiskit_ibm_runtime import Batch, SamplerV2

    qubits = sorted({q for c in circuits for q in measured_qubits(c["tqc"])})
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    logged = []
    if args.local:
        sampler, batch = SamplerV2(mode=backend), None
    else:
        batch = Batch(backend=backend)
        sampler = SamplerV2(mode=batch)
    try:
        for name in names:
            mine = [c for c in circuits if c["name"] == name]
            order = job_order(name, len(mine))
            ordered = [mine[i] for i in order]
            job = sampler.run([c["tqc"] for c in ordered], shots=args.shots)
            entry = dict(time=stamp, job_id=job.job_id(), backend=backend.name, account=args.account,
                         block=args.block, local=bool(args.local), instance=name, shots=args.shots,
                         circuits=[dict(arm=c["arm"], p=c["p"], qubits=measured_qubits(c["tqc"]),
                                        two_qubit_gates=c["two_qubit_gates"], depth=c["depth"]) for c in ordered],
                         purpose=f"E4 hardware block {args.block}")
            logged.append((entry, job))
            if not args.local:  # logged at once, so a later failure cannot lose a job id
                with JOBS.open("a") as fh:
                    fh.write(json.dumps(entry) + "\n")
            print(f"  {name}: job {entry['job_id']} ({len(ordered)} circuits)", flush=True)
        cal_file = RESULTS / f"hw_m3_block{args.block}_{backend.name}{'_local' if args.local else ''}.json"
        if not args.local:
            import mthree
            print(f"  M3 calibration of {len(qubits)} qubits: submitting and waiting for it", flush=True)
            try:  # synchronous, so the job enters the batch before it is closed and the file is written
                mit = mthree.M3Mitigation(backend)
                mit.cals_from_system(qubits, shots=args.cal_shots, runtime_mode=batch, cals_file=str(cal_file),
                                     async_cal=False)
                print(f"  M3 calibration written to {cal_file.name}", flush=True)
            except Exception as e:  # the block's jobs are already submitted and logged
                print(f"  M3 calibration FAILED: {e!r}", flush=True)
    finally:
        if batch is not None:
            batch.close()  # no new jobs; the submitted ones still run
    if args.local:
        for entry, job in logged:
            write_rows(entry, job.result(), None)


def write_rows(entry: dict, result, mit, usage: float | None = None) -> None:
    rows = block_rows([entry["instance"]])
    with (LOCAL if entry["local"] else HARDWARE).open("a") as fh:
        for i, c in enumerate(entry["circuits"]):
            r = rows[(rows.arm == c["arm"]) & (rows.p == c["p"])].iloc[0]
            _, model, C, opt, feas = E4.circuit_from_row(r.path, r.to_dict())
            n = int(r.n)
            counts = result[i].data.meas.get_counts()
            raw = counts_to_probabilities(counts, n)
            row = dict(name=entry["instance"], regime=E4.regime_of(entry["instance"]), n=n, arm=c["arm"], p=c["p"],
                       backend=entry["backend"], block=entry["block"], job_id=entry["job_id"], local=entry["local"],
                       shots=entry["shots"], position=i, two_qubit_gates=c["two_qubit_gates"],
                       qpu_seconds_job=usage,
                       **{f"model_{k}": v for k, v in E4.shot_measures(model, C, opt, feas).items()},
                       **{f"hw_{k}": v for k, v in E4.shot_measures(raw, C, opt, feas).items()})
            if mit is not None:
                quasi = mit.apply_correction(counts, c["qubits"])
                prob = quasi.nearest_probability_distribution()
                row.update({f"hwm3_{k}": v for k, v in
                            E4.shot_measures(counts_to_probabilities(prob, n), C, opt, feas).items()})
            fh.write(json.dumps(row) + "\n")


def fetch(args) -> None:
    from qiskit_ibm_runtime import QiskitRuntimeService
    import mthree

    service = QiskitRuntimeService(name=args.account)
    entries = [json.loads(line) for line in JOBS.read_text().splitlines()]
    entries = [e for e in entries if e["block"] == args.block and not e["local"]]
    done = set()
    if HARDWARE.exists():
        done = {json.loads(line)["job_id"] for line in HARDWARE.read_text().splitlines()}
    for e in entries:
        if e["job_id"] in done:
            continue
        job = service.job(e["job_id"])
        status = str(job.status())
        if "DONE" not in status:
            print(f"  {e['instance']}: {status}")
            continue
        cal = RESULTS / f"hw_m3_block{e['block']}_{e['backend']}.json"
        mit = None
        if cal.exists():
            mit = mthree.M3Mitigation(service.backend(e["backend"]))
            mit.cals_from_file(str(cal))
        usage = job.usage()
        write_rows(e, job.result(), mit, usage)
        print(f"  {e['instance']}: {len(e['circuits'])} circuits, {usage} QPU s, M3 {'yes' if mit else 'not yet'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=["plan", "submit", "fetch"])
    ap.add_argument("--backend", default="fake_fez")
    ap.add_argument("--account", default="open")
    ap.add_argument("--shots", type=int, default=SHOTS)
    ap.add_argument("--cal-shots", type=int, default=10000)
    ap.add_argument("--budget", type=float, default=540.0, help="QPU seconds for the block")
    ap.add_argument("--block", type=int, default=1)
    ap.add_argument("--instances", nargs="*", default=None)
    ap.add_argument("--only-binding-p1-added", action="store_true",
                    help="the last fallback: the added arms at depth 1 only")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--local", action="store_true", help="run on the fake backend in Aer; no QPU time")
    args = ap.parse_args()
    {"plan": plan, "submit": submit, "fetch": fetch}[args.action](args)


if __name__ == "__main__":
    main()
