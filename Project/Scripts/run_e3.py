"""E3: QAOA on the feasible subspace with trained angles, the surrogate phase layers, and the penalty arm
(proposal Sections 2.5, 2.7 to 2.10; experiment E3).

    .venv/bin/python Project/Scripts/run_e3.py surrogate --workers 10   # q fitted to plain SAMC and to SAMC + tail
    .venv/bin/python Project/Scripts/run_e3.py anneal --workers 10      # trotterized annealing over total times
    .venv/bin/python Project/Scripts/run_e3.py pilot --workers 10       # trainer settings, on two other instances
    .venv/bin/python Project/Scripts/run_e3.py train --workers 12 --stage trainers   # SPSA vs SGLD vs COBYLA
    .venv/bin/python Project/Scripts/run_e3.py train --workers 12 --stage losses     # mean vs CVaR
    .venv/bin/python Project/Scripts/run_e3.py penalty --workers 12     # the penalty arm on {0,1}^n

Instances: the E2 gate instances with at most 5e4 feasible states (14 of them). Mixer: the complete graph.

Arms (phase layer / loss):

* ``std``: the cost scaled to [0, 1] on F_k, for both;
* ``sqrt`` and ``pow.25``: the concave controls given the optimum, for both;
* ``logrank-exact``: f_1 from the exact density of states, for both (the oracle);
* ``logrank``: f-hat_1 from SAMC with the tail archive (B = 1e7, K = 100, seed 0: the E3 estimator), for both;
* ``logrank-plain``: f-hat_1 from plain binned SAMC (same run), for both;
* ``q-<pattern>`` and ``q-<pattern>-plain``: the quadratic surrogate of Section 2.5 fitted to the tail estimate
  or the plain one, scaled to [0, 1] on F_k, as the phase layer; the loss is the tail estimate f-hat_1;
* the penalty arm (``penalty`` phase): C + rho (|x| - k)^2 scaled to [0, 1] on {0,1}^n, from |+>^n with the
  transverse-field mixer, on the instances with n <= 20; P_opt counts every shot.

Training: every run starts from the TQA angles of the best step on a grid (one evaluation each) and has
EVAL_BUDGET loss evaluations of SHOTS shots in all; the final angles are scored exactly (P_opt, approximation
ratio, the exact loss). The trainers' settings come from the ``pilot`` phase on two instances outside the E3 set
(``PILOT``) and are fixed in TRAINER_SETTINGS before the main runs.

Rows go to Results/e3/*.jsonl, one per task; a rerun skips the rows already there.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one thread per worker process, set before numpy and numba load

import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcqaoa import surrogate as S  # noqa: E402
from mcqaoa import transforms as T  # noqa: E402
from mcqaoa.estimates import samc_two_stage  # noqa: E402
from mcqaoa.feasible import FeasibleSpace, XYMixer, feasible_costs, johnson_hamiltonian  # noqa: E402
from mcqaoa.instances import DATA_DIR, load_instance  # noqa: E402
from mcqaoa.penalty import full_costs, hamming_weights, penalty_costs  # noqa: E402
from mcqaoa.qaoa import (QAOA, JohnsonHamiltonian, KrylovMixer, Loss, TransverseFieldMixer,  # noqa: E402
                         measures, tqa_angles, tts99)
from mcqaoa.spectrum import minimum_gap  # noqa: E402
from mcqaoa.training import Budget, cobyla, spsa, tqa_scan  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "Results" / "e3"
E2 = ROOT / "Results" / "e2"
THRESHOLDS = ROOT / "Results" / "thresholds" / "thresholds.csv"

MAX_STATES, MIN_STATES = 50_000, 500
SAMC_BUDGET, SAMC_THIN, TAIL_K = 10_000_000, 200, 100
SURROGATE_SEEDS = 5
TEMPERED = 0.25                 # the check of Section 2.5: bin weights times g-hat^gamma
EVAL_BUDGET, SHOTS = 800, 1000
DTS = np.geomspace(0.1, 50.0, 12)                      # the TQA scan's steps
ANNEAL_T = (1, 3, 10, 30, 100, 300, 1000)              # total annealing times
ANNEAL_DT = 0.25                                        # trotter step of the annealing runs
DEPTHS = (1, 2, 4, 8)
TRAIN_SEEDS = 5
LOSSES = {"mean": None, "cvar0.25": 0.25, "cvar0.1": 0.1}
PENALTY_MAX_N = 20
PILOT = ("synthetic_wdn_020nodes_seed1_4cap", "synthetic_wdn_010nodes_seed2_4cap")

# fixed from the pilot (Results/e3/pilot.jsonl: 384 runs on PILOT, mean rank of the final exact loss within each
# trainer) before any main run. Each trainer's best setting lies on the edge of its grid (largest c and step0,
# smallest T0, largest rhobeg). SGLD keeps SPSA's gains, so the two differ only by the Langevin noise.
TRAINER_SETTINGS = {
    "spsa": dict(c=0.2, step0=0.2),
    "sgld": dict(c=0.2, step0=0.2, T0=0.001),
    "cobyla": dict(rhobeg=0.3),
}


# ---------------------------------------------------------------- instances and arms
def e3_instances(names=None) -> pd.DataFrame:
    d = pd.read_csv(THRESHOLDS)
    d["F"] = [comb(int(n), int(k)) for n, k in zip(d.n, d.k)]
    if names:
        d = d[d.name.isin(names)].copy()
    else:
        syn = (d.kind == "synthetic") & (d.regime == "binding") & (d.n <= 30)
        d = d[(syn | (d.kind == "real")) & (d.F >= MIN_STATES) & (d.F <= MAX_STATES)].copy()
    d["path"] = [str(DATA_DIR / kind / f"{name}.json") for kind, name in zip(d.kind, d.name)]
    return d.sort_values(["F", "name"]).reset_index(drop=True)


@lru_cache(maxsize=2)
def enumerated(path: str):
    inst = load_instance(path)
    space = FeasibleSpace(inst.n, inst.k)
    E = feasible_costs(inst, space)
    return inst, space, E, E <= E.min() + 1e-9 * (E.max() - E.min())


@lru_cache(maxsize=2)
def mixer(path: str, kind: str = "complete"):
    inst, space, _, _ = enumerated(path)
    H = JohnsonHamiltonian(space) if kind == "complete" else XYMixer(space, inst.edges).hamiltonian()
    return KrylovMixer(H)


def dos_file(name: str, plain: bool, seed: int = 0) -> Path:
    tag = "" if plain else f"__K{TAIL_K}"
    return E2 / "samc" / f"{name}__B{SAMC_BUDGET:.0e}__s{seed}__d0{tag}.npz"


def load_dos(name: str, plain: bool, seed: int = 0):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_e2 import load_dos as _load
    return _load(dos_file(name, plain, seed))


def surrogate_file(name: str, seed: int, plain: bool, pattern: str, tempered: float = 0.0) -> Path:
    tag = f"__g{tempered:g}" if tempered else ""
    return RESULTS / "surrogates" / f"{name}__s{seed}__{'plain' if plain else f'K{TAIL_K}'}__{pattern}{tag}.npz"


def load_surrogate(path: Path) -> S.Surrogate:
    z = np.load(path)
    return S.Surrogate(n=int(z["n"]), b0=float(z["b0"]), b=z["b"], pairs=z["pairs"], bij=z["bij"],
                       pattern=str(z["pattern"]))


@lru_cache(maxsize=4)
def arm_values(path: str, name: str, arm: str) -> tuple[np.ndarray, np.ndarray]:
    """(phase values, loss values) of an XY arm on F_k."""
    _, space, E, _ = enumerated(path)
    if arm == "std":
        f = T.scale_to_unit(E)
        return f, f
    if arm in ("sqrt", "pow.25"):
        f = T.concave_power(E, 0.5 if arm == "sqrt" else 0.25)
        return f, f
    if arm == "logrank-exact":
        f = T.multicanonical(E, 1.0)
        return f, f
    if arm in ("logrank", "logrank-plain"):
        f = load_dos(name, plain=arm.endswith("plain")).transform(E, 1.0)
        return f, f
    if arm.startswith("q-"):
        _, pattern, *rest = arm.split("-")
        q = load_surrogate(surrogate_file(name, 0, plain=bool(rest), pattern=pattern))
        return T.scale_to_unit(q.on_combos(space.combos)), load_dos(name, plain=False).transform(E, 1.0)
    raise ValueError(f"unknown arm {arm}")


def rng_for(*parts) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(json.dumps(parts).encode()))


# ---------------------------------------------------------------- the surrogate phase
def run_surrogate(path: str, name: str, seed: int, plain: bool) -> list[dict]:
    t0 = time.time()
    inst, space, E, opt = enumerated(path)
    dos = samc_two_stage(inst, SAMC_BUDGET, seed, tail_states=0 if plain else TAIL_K, thin=SAMC_THIN)
    reference = load_dos(name, plain, seed)
    same_chain = bool(np.allclose(dos.log_g, reference.log_g, equal_nan=True)) if reference is not None else None
    HM = johnson_hamiltonian(space)  # real, for the eigensolver
    rows = []
    fits = [(p, 0.0) for p in S.PATTERNS] + ([("all", TEMPERED)] if seed == 0 else [])
    for pattern, tempered in fits:
        data = S.fit_data(dos, inst.n, inst.k, tempered=tempered)
        q = S.fit_surrogate(data, inst.n, inst.edges, pattern)
        qF = q.on_combos(space.combos)
        out = surrogate_file(name, seed, plain, pattern, tempered)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, n=q.n, b0=q.b0, b=q.b, pairs=q.pairs, bij=q.bij, pattern=q.pattern)
        g = minimum_gap(HM, T.scale_to_unit(qF))
        rows.append(dict(name=name, seed=seed, estimate="plain" if plain else f"K{TAIL_K}", pattern=pattern,
                         tempered=tempered, **S.diagnostics(q, data, qF, opt), gap=g.gap, s=g.s,
                         final_gap=g.final_gap, same_chain=same_chain, seconds=round(time.time() - t0, 1)))
    return rows


# ---------------------------------------------------------------- the anneal phase
def run_anneal(path: str, name: str, arm: str) -> list[dict]:
    t0 = time.time()
    _, _, E, opt = enumerated(path)
    phase, loss_values = arm_values(path, name, arm)
    circuit = QAOA(mixer(path), phase)
    rows = []
    for total in ANNEAL_T:
        p = int(np.ceil(total / ANNEAL_DT))
        prob = circuit.probabilities(tqa_angles(p, total / p))
        rows.append(dict(name=name, arm=arm, T=total, p=p, **measures(prob, E, opt),
                         loss=Loss(loss_values).exact(prob), seconds=round(time.time() - t0, 1)))
    return rows


# ---------------------------------------------------------------- training
def train_one(circuit: QAOA, loss: Loss, p: int, trainer: str, settings: dict, rng, budget_size: int,
              shots: int):
    budget = Budget(lambda th: loss.sampled(circuit.probabilities(th), shots, rng), budget_size)
    theta0, dt = tqa_scan(budget, lambda d: tqa_angles(p, d), DTS)
    if trainer == "cobyla":
        res = cobyla(budget, theta0, **settings)
    else:
        res = spsa(budget, theta0, rng, **settings)
    return res, theta0, dt, budget.used


def scored(prob, E, opt, loss_values, feasible=None) -> dict:
    m = measures(prob, E, opt, feasible)
    m.update({f"loss_{k}": Loss(loss_values, eta).exact(prob) for k, eta in LOSSES.items()})
    m["tts99_shots"] = tts99(m["p_opt"])
    return m


def run_train(path: str, name: str, arm: str, trainer: str, loss_name: str, p: int, seed: int,
              settings: dict | None = None, tag: str = "") -> dict:
    t0 = time.time()
    _, _, E, opt = enumerated(path)
    phase, loss_values = arm_values(path, name, arm)
    circuit = QAOA(mixer(path), phase)
    loss = Loss(loss_values, LOSSES[loss_name])
    settings = TRAINER_SETTINGS[trainer] if settings is None else settings
    rng = rng_for(name, arm, trainer, loss_name, p, seed, tag)
    res, theta0, dt, used = train_one(circuit, loss, p, trainer, settings, rng, EVAL_BUDGET, SHOTS)
    start = scored(circuit.probabilities(theta0), E, opt, loss_values)
    final = scored(circuit.probabilities(res.theta), E, opt, loss_values)
    eff = res.effective_temperature
    return dict(name=name, arm=arm, trainer=trainer, loss=loss_name, p=p, seed=seed, tag=tag, settings=settings,
                dt0=dt, evals=used, iterations=res.iterations, **{f"start_{k}": v for k, v in start.items()},
                **final, theta=res.theta.tolist(), trace=res.losses[::10].round(5).tolist(),
                temp_first=float(res.temperature[0]) if res.temperature.size else None,
                temp_last=float(res.temperature[-1]) if res.temperature.size else None,
                eff_temp_first=float(eff[0]) if eff.size else None,
                eff_temp_last=float(eff[-1]) if eff.size else None,
                seconds=round(time.time() - t0, 1))


# ---------------------------------------------------------------- the penalty arm
@lru_cache(maxsize=1)
def full_space(path: str):
    inst = load_instance(path)
    C = full_costs(inst)
    w = hamming_weights(inst.n)
    feas = w == inst.k
    cf = C[feas]
    opt = feas & (C <= cf.min() + 1e-9 * (cf.max() - cf.min()))
    return inst, C, w, feas, opt


def penalty_grid(row) -> list[tuple[str, float]]:
    if row.regime == "binding":
        grid = [(f"rho*x{r:g}", r * row.rho_star) for r in (0, 0.25, 0.5, 0.9, 1.1, 1.5, 2, 4, 8)]
        return grid + [("rho_det", row.rho_det)]
    return [(f"rho_detx{r:g}", r * row.rho_det) for r in (0, 0.01, 0.03, 0.1, 0.3, 1)]


def run_penalty(path: str, name: str, label: str, rho: float, loss_name: str, p: int, seed: int) -> dict:
    t0 = time.time()
    inst, C, w, feas, opt = full_space(path)
    f = T.scale_to_unit(penalty_costs(C, w, inst.k, rho))
    circuit = QAOA(TransverseFieldMixer(inst.n), f)
    loss = Loss(f, LOSSES[loss_name])
    rng = rng_for(name, "penalty", label, loss_name, p, seed)
    res, theta0, dt, used = train_one(circuit, loss, p, "spsa", TRAINER_SETTINGS["spsa"], rng, EVAL_BUDGET, SHOTS)
    start = scored(circuit.probabilities(theta0), C, opt, f, feas)
    final = scored(circuit.probabilities(res.theta), C, opt, f, feas)
    return dict(name=name, arm="penalty", rho_label=label, rho=rho, trainer="spsa", loss=loss_name, p=p,
                seed=seed, dt0=dt, evals=used, **{f"start_{k}": v for k, v in start.items()}, **final,
                theta=res.theta.tolist(), seconds=round(time.time() - t0, 1))


# ---------------------------------------------------------------- driver
def key(row: dict, fields) -> str:
    return json.dumps({f: row.get(f) for f in fields}, sort_keys=True, default=str)


KEYS = {
    "surrogate": ("name", "seed", "estimate"),
    "anneal": ("name", "arm"),
    "pilot": ("name", "arm", "trainer", "loss", "p", "seed", "tag"),
    "train": ("name", "arm", "trainer", "loss", "p", "seed", "tag"),
    "penalty": ("name", "rho_label", "loss", "p", "seed"),
}


def done_keys(path: Path, fields) -> set[str]:
    if not path.exists():
        return set()
    return {key(json.loads(line), fields) for line in path.read_text().splitlines() if line.strip()}


def pilot_tasks(inst: pd.DataFrame) -> list[tuple]:
    grid = [("spsa", dict(c=c, step0=s), f"c{c:g}_s{s:g}") for c in (0.05, 0.1, 0.2) for s in (0.05, 0.1, 0.2)]
    grid += [("sgld", dict(c=0.1, step0=0.1, T0=t), f"T{t:g}") for t in (0.001, 0.003, 0.01, 0.03)]
    grid += [("cobyla", dict(rhobeg=r), f"r{r:g}") for r in (0.05, 0.1, 0.3)]
    return [(r.path, r.name, arm, trainer, "mean", p, seed, settings, tag) for r in inst.itertuples()
            for arm in ("std", "logrank-exact") for p in (2, 6) for seed in range(3)
            for trainer, settings, tag in grid]


def train_tasks(inst: pd.DataFrame, stage: str) -> list[tuple]:
    if stage == "trainers":
        arms, trainers, losses = ("std", "sqrt", "logrank", "q-pipe", "q-all"), ("spsa", "sgld", "cobyla"), ("mean",)
    elif stage == "losses":
        arms, trainers, losses = ("std", "logrank", "q-pipe"), ("spsa",), ("cvar0.25", "cvar0.1")
    else:
        raise ValueError(stage)
    return [(r.path, r.name, arm, tr, ls, p, seed) for r in inst.itertuples() for arm in arms for tr in trainers
            for ls in losses for p in DEPTHS for seed in range(TRAIN_SEEDS)]


def run_pool(fn, tasks, out: Path, fields, workers: int, label: str, many: bool = False) -> None:
    done = done_keys(out, fields)
    print(f"{label}: {len(tasks)} tasks", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex, out.open("a") as fh:
        futures = {ex.submit(fn, *t): t for t in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                result = fut.result()
            except Exception as e:  # report and go on; a rerun picks the task up again
                print(f"  FAILED {futures[fut][1:]}: {e!r}", flush=True)
                continue
            for row in (result if many else [result]):
                if key(row, fields) not in done:
                    fh.write(json.dumps(row, default=float) + "\n")
            fh.flush()
            if i % 50 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("phase", choices=["surrogate", "anneal", "pilot", "train", "penalty"])
    ap.add_argument("--stage", choices=["trainers", "losses"], default="trainers")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    inst = e3_instances(PILOT if args.phase == "pilot" else None)
    if args.only:
        inst = inst[inst.name.isin(args.only)]

    if args.phase == "surrogate":
        out = RESULTS / "surrogate.jsonl"
        done = done_keys(out, KEYS["surrogate"])
        tasks = [(r.path, r.name, s, plain) for r in inst.sort_values("F", ascending=False).itertuples()
                 for s in range(SURROGATE_SEEDS) for plain in (False, True)
                 if key(dict(name=r.name, seed=s, estimate="plain" if plain else f"K{TAIL_K}"), KEYS["surrogate"])
                 not in done]
        run_pool(run_surrogate, tasks, out, KEYS["surrogate"], args.workers, "surrogate", many=True)
    elif args.phase == "anneal":
        out = RESULTS / "anneal.jsonl"
        done = done_keys(out, KEYS["anneal"])
        arms = ("std", "sqrt", "pow.25", "logrank-exact", "logrank", "logrank-plain",
                "q-pipe", "q-all", "q-lasso", "q-pipe-plain", "q-all-plain", "q-lasso-plain")
        tasks = [(r.path, r.name, a) for r in inst.sort_values("F", ascending=False).itertuples() for a in arms
                 if key(dict(name=r.name, arm=a), KEYS["anneal"]) not in done]
        run_pool(run_anneal, tasks, out, KEYS["anneal"], args.workers, "anneal", many=True)
    elif args.phase == "pilot":
        out = RESULTS / "pilot.jsonl"
        done = done_keys(out, KEYS["pilot"])
        tasks = [t for t in pilot_tasks(inst) if key(dict(name=t[1], arm=t[2], trainer=t[3], loss=t[4], p=t[5],
                                                         seed=t[6], tag=t[8]), KEYS["pilot"]) not in done]
        run_pool(run_train, tasks, out, KEYS["pilot"], args.workers, "pilot")
    elif args.phase == "train":
        out = RESULTS / "train.jsonl"
        done = done_keys(out, KEYS["train"])
        tasks = [t for t in train_tasks(inst, args.stage)
                 if key(dict(name=t[1], arm=t[2], trainer=t[3], loss=t[4], p=t[5], seed=t[6], tag=""),
                        KEYS["train"]) not in done]
        tasks.sort(key=lambda t: (t[1], t[2]))  # keeps each worker's caches warm
        run_pool(run_train, tasks, out, KEYS["train"], args.workers, f"train ({args.stage})")
    elif args.phase == "penalty":
        out = RESULTS / "penalty.jsonl"
        done = done_keys(out, KEYS["penalty"])
        tasks = [(r.path, r.name, label, rho, ls, p, seed) for r in inst[inst.n <= PENALTY_MAX_N].itertuples()
                 for label, rho in penalty_grid(r) for ls in ("mean", "cvar0.1") for p in (1, 2, 4)
                 for seed in range(3)
                 if key(dict(name=r.name, rho_label=label, loss=ls, p=p, seed=seed), KEYS["penalty"]) not in done]
        # In layers: seed 0 over the whole grid first (p = 1, 2, then 4), then seeds 1 and 2, so a run stopped
        # early still covers every instance and rho; the pool starts tasks in this order.
        tasks.sort(key=lambda t: (t[6], t[5] == 4, t[5]))
        run_pool(run_penalty, tasks, out, KEYS["penalty"], args.workers, "penalty")


if __name__ == "__main__":
    main()
