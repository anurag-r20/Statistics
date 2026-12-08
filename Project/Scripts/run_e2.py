"""E2: minimum annealing gaps on water networks with exact, binned and SAMC-estimated densities of states, and the
truncation experiment (proposal Section 3, E2; the decision gate of December 6).

    .venv/bin/python Project/Scripts/run_e2.py samc --workers 10                  # SAMC estimates and their errors
    .venv/bin/python Project/Scripts/run_e2.py census --workers 4                 # SAMC with the lowest-bin census
    .venv/bin/python Project/Scripts/run_e2.py archive --workers 10               # SAMC with the K-state tail archive
    .venv/bin/python Project/Scripts/run_e2.py gaps --workers 8 --stage core      # the gate's comparisons
    .venv/bin/python Project/Scripts/run_e2.py gaps --workers 8 --stage tailK     # the tail archive's searches
    .venv/bin/python Project/Scripts/run_e2.py gaps --workers 8 --stage extended  # alpha < 1, controls, budgets

``--heldout`` runs any phase on the held-out instances instead (HELDOUT: the two n = 30, k = 6 synthetic
networks, 593,775 states each, above the gate's 5e5 limit and not used to choose any setting) and writes to
Results/e2/heldout/.

Instances: the synthetic networks of 10 to 30 junctions at the binding (smaller) budget, and every real network
instance, with at most 5e5 feasible states (sparse matrices). Mixers: the complete graph and the pipe graph.

Variants (the transform is f_alpha with alpha = 1 unless stated):

* ``exact``: the per-state density of states (the pilot's), plus the standard cost and the controls;
* ``binned``: exact counts in 100 equal bins over the cost range, interpolated (binning bias only);
* ``samc``: two-stage SAMC with budget B and no knowledge of the optimum (binning bias and Monte Carlo error);
* ``trunc``: exact counts in 100 bins over the states at or above E_c, the (d + 1)-th lowest cost, with the best d
  states hidden and filled by the linear rule (the gap) or the flat rule (the gap above the band of tied states);
* ``trunc-samc``: the same with SAMC run under the floor E_c;
* ``tail`` and ``tail-samc``: the binned and SAMC estimates with an exact tail, which restores the per-state ranks
  at the bottom of the spectrum that binning removes. Two versions: ``b`` = TAIL_BINS, every state in the lowest
  5 bins (the gate's census, its width chosen on these instances), and ``K`` in TAIL_STATES, the K lowest distinct
  states (the tail archive, K fixed in advance; the estimator from E3 on). The ``tail`` family has exact counts,
  the oracle limit; ``tail-samc`` has the states the SAMC chain visited.

The complete mixer is applied in factored form (``feasible.johnson_hamiltonian``) for the searches run after the
gate (the tail archive and the held-out instances); it equals the stored matrix to rounding. The rule that leaves
the complete mixer out above 5e7 stored nonzeros now only keeps the gate's instance set fixed.

Rows go to Results/e2/gaps.jsonl and Results/e2/samc.jsonl, one per task; a rerun skips the rows already there.
"""

from __future__ import annotations

import os

# one BLAS thread per worker process; set before numpy loads, or each worker starts a full thread pool
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcqaoa import transforms as T  # noqa: E402
from mcqaoa.estimates import BinnedDOS, cutoff, exact_binned, samc_two_stage  # noqa: E402
from mcqaoa.feasible import FeasibleSpace, XYMixer, complete_pairs, feasible_costs, johnson_hamiltonian  # noqa: E402
from mcqaoa.instances import DATA_DIR, load_instance  # noqa: E402
from mcqaoa.samc import exact_log_g  # noqa: E402
from mcqaoa.spectrum import minimum_band_gap, minimum_gap  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "Results" / "e2"  # --heldout: RESULTS / "heldout"
THRESHOLDS = Path(__file__).resolve().parents[1] / "Results" / "thresholds" / "thresholds.csv"
MAX_STATES = 500_000
MIN_STATES_DOS = 500          # binned, SAMC and truncation variants need enough states to bin
N_REGIONS = 100
BUDGETS = (10_000_000, 1_000_000, 100_000_000)  # the first is the gap study's; all get error statistics
SEEDS_BY_BUDGET = {10_000_000: 20, 1_000_000: 20, 100_000_000: 5}
SAMC_SEEDS = 20               # SAMC runs per instance for the error statistics
GAP_SEEDS = 5                 # of which this many get a gap search
TRUNC_SEEDS = 3
HIDDEN = (10, 100, 1000)
FLAT_MAX_BAND = 120           # the flat rule needs D + 1 eigenvalues; larger bands are skipped
FLAT_MAX_STATES_D100 = 50_000
MIXERS = ("complete", "pipe")
ALPHAS = {"a=1": 1.0, "a=0.5": 0.5, "a=0.3": 0.3}
GRID_S = np.linspace(0.02, 0.98, 41)  # the coarse grid of spectrum.minimum_gap, stored per row
TAIL_BINS = 5                 # the exact tail covers the lowest 5 of the 100 bins
TAIL_SEEDS = 3                # SAMC seeds (budget BUDGETS[0]) with a census, all of them searched
TAIL_STATES = (100, 200)      # the tail archive's sizes, fixed before any run
ARCHIVE_SEEDS = 5             # SAMC seeds (budget BUDGETS[0]) with a tail archive, all of them searched
HELDOUT = ("synthetic_wdn_030nodes_seed2_6cap", "synthetic_wdn_030nodes_seed4_6cap")


# ---------------------------------------------------------------- instances


def e2_instances(max_states: int = MAX_STATES, heldout: bool = False) -> pd.DataFrame:
    """The E2 instance set (or the held-out one), smallest first, with each instance's regime from the threshold
    run."""
    d = pd.read_csv(THRESHOLDS)
    d["F"] = [comb(int(n), int(k)) for n, k in zip(d.n, d.k)]
    if heldout:
        d = d[d.name.isin(HELDOUT)].copy()
    else:
        syn = (d.kind == "synthetic") & (d.regime == "binding") & (d.n <= 30)
        real = d.kind == "real"
        d = d[(syn | real) & (d.F <= max_states) & (d.F >= 2)].copy()
    d["path"] = [str(DATA_DIR / kind / f"{name}.json") for kind, name in zip(d.kind, d.name)]
    return d.sort_values(["F", "name"]).reset_index(drop=True)


@lru_cache(maxsize=1)
def enumerated(path: str):
    inst = load_instance(path)
    space = FeasibleSpace(inst.n, inst.k)
    return inst, space, feasible_costs(inst, space)


@lru_cache(maxsize=1)
def mixer_hamiltonian(path: str, mixer: str, factored: bool = True):
    """The normalized mixer; the complete one factored through F_{k-1} unless ``factored`` is False (the gate's
    searches used the stored matrix)."""
    inst, space, _ = enumerated(path)
    if mixer == "complete" and factored:
        return johnson_hamiltonian(space)
    pairs = complete_pairs(inst.n) if mixer == "complete" else inst.edges
    return XYMixer(space, pairs).hamiltonian()


# ---------------------------------------------------------------- SAMC phase


def samc_file(name: str, budget: int, seed: int, hidden: int) -> Path:
    return RESULTS / "samc" / f"{name}__B{budget:.0e}__s{seed}__d{hidden}.npz"


def archive_file(name: str, budget: int, seed: int, states: int) -> Path:
    return RESULTS / "samc" / f"{name}__B{budget:.0e}__s{seed}__d0__K{states}.npz"


def samc_specs(F: int, budgets=BUDGETS) -> list[tuple[int, int, int]]:
    """(budget, seed, hidden) for every SAMC run of an instance: the full runs, then the truncated ones."""
    if F < MIN_STATES_DOS:
        return []
    specs = [(b, s, 0) for b in budgets for s in range(SEEDS_BY_BUDGET[b])]
    if BUDGETS[0] in budgets:
        specs += [(BUDGETS[0], s, d) for d in HIDDEN if F >= 10 * d for s in range(TRUNC_SEEDS)]
    return specs


def census_file(name: str, budget: int, seed: int, bins: int) -> Path:
    return RESULTS / "samc" / f"{name}__B{budget:.0e}__s{seed}__d0__tail{bins}.npz"


def load_dos(path: Path) -> BinnedDOS | None:
    try:
        z = np.load(path)
        tail = dict(tail_costs=z["tail_costs"], tail_level=float(z["tail_level"])) if "tail_costs" in z else {}
        if "tail_counts" in z:
            tail["tail_counts"] = z["tail_counts"]
        return BinnedDOS(levels=z["levels"], log_g=z["log_g"], e_low=float(z["e_low"]), e_high=float(z["e_high"]),
                         source="samc", steps=int(z["steps"]), flatness=float(z["flatness"]),
                         acceptance_rate=float(z["acceptance_rate"]), **tail)
    except (OSError, KeyError, ValueError, EOFError):
        return None


def save_dos(path: Path, dos: BinnedDOS) -> None:
    tail = {} if dos.tail_costs is None else dict(tail_costs=dos.tail_costs, tail_level=dos.tail_level)
    if dos.tail_counts is not None:
        tail["tail_counts"] = dos.tail_counts
    np.savez(path, levels=dos.levels, log_g=dos.log_g, e_low=dos.e_low, e_high=dos.e_high, steps=dos.steps,
             flatness=dos.flatness, acceptance_rate=dos.acceptance_rate, **tail)


def run_census_one(path: str, name: str, seed: int) -> dict:
    """SAMC (budget BUDGETS[0]) with a census of its lowest TAIL_BINS bins; the chain must match the plain run."""
    inst, _, E = enumerated(path)
    out = census_file(name, BUDGETS[0], seed, TAIL_BINS)
    t = time.time()
    dos = load_dos(out) if out.exists() else None
    if dos is None:
        dos = samc_two_stage(inst, BUDGETS[0], seed, n_regions=N_REGIONS, census_bins=TAIL_BINS)
        save_dos(out, dos)
    plain = load_dos(samc_file(name, BUDGETS[0], seed, 0))
    in_tail = int(np.sum(E <= dos.tail_level + 1e-9 * (E.max() - E.min())))
    return dict(name=name, budget=BUDGETS[0], seed=seed, hidden=0, census_bins=TAIL_BINS,
                seconds=round(time.time() - t, 2), census=int(len(dos.tail_costs)), states_in_tail=in_tail,
                census_complete=bool(len(dos.tail_costs) == in_tail),
                chain_matches_plain=bool(plain is not None and np.array_equal(plain.log_g, dos.log_g)))


def run_archive_one(path: str, name: str, seed: int, states: int) -> dict:
    """SAMC (budget BUDGETS[0]) with a tail archive of ``states`` states, against the exact tail of the same size
    (the archive is exact if the chain visited every state below its cutoff) and the plain run's chain."""
    inst, _, E = enumerated(path)
    out = archive_file(name, BUDGETS[0], seed, states)
    t = time.time()
    dos = load_dos(out) if out.exists() else None
    reused = dos is not None
    if dos is None:
        dos = samc_two_stage(inst, BUDGETS[0], seed, n_regions=N_REGIONS, tail_states=states)
        save_dos(out, dos)
    seconds = float("nan") if reused else time.time() - t
    plain = load_dos(samc_file(name, BUDGETS[0], seed, 0))
    oracle = exact_binned(E, n_regions=N_REGIONS, tail_states=states)
    tol = 1e-9 * (E.max() - E.min())
    below = np.sort(E[E <= dos.tail_level + tol])  # every state the tail claims to hold
    tail = np.sort(dos.tail_costs)
    counts = np.asarray(dos.tail_counts, dtype=float)
    return dict(name=name, budget=BUDGETS[0], seed=seed, hidden=0, tail_states=states, seconds=round(seconds, 2),
                tail=int(tail.size), states_below_top=int(below.size),
                tail_exact=bool(tail.size == below.size and np.allclose(tail, below, atol=tol)),
                same_as_oracle=bool(tail.size == oracle.tail_costs.size and
                                    np.allclose(tail, oracle.tail_costs, atol=tol)),
                min_entries=int(counts.min()) if counts.size else 0,
                singleton_share=float(np.mean(counts == 1)) if counts.size else float("nan"),
                good_turing=float(np.sum(counts == 1) / counts.sum()) if counts.size else float("nan"),
                chain_matches_plain=bool(plain is not None and np.array_equal(plain.log_g, dos.log_g)))


def run_samc_one(path: str, name: str, spec: tuple[int, int, int]) -> dict:
    """One SAMC run and its errors against enumeration; an estimate already on disk is reused, not rerun."""
    inst, _, E = enumerated(path)
    budget, seed, hidden = spec
    out = samc_file(name, budget, seed, hidden)
    floor = cutoff(E, hidden) if hidden else -np.inf
    t = time.time()
    dos = load_dos(out) if out.exists() else None
    reused = dos is not None
    if dos is None:
        dos = samc_two_stage(inst, budget, seed, n_regions=N_REGIONS, e_floor=floor)
        save_dos(out, dos)
    seconds = float("nan") if reused else time.time() - t
    exact_v = T.log_rank(E)
    same_bins = exact_binned(E, e_floor=floor, levels=dos.levels)
    nonempty = np.isfinite(same_bins.log_g)
    visible = E >= floor
    v_hat = dos.log_rank(E[visible])
    return dict(
        name=name, budget=budget, seed=seed, hidden=hidden, steps=dos.steps, seconds=round(seconds, 2),
        found_lowest=bool(abs(dos.e_low - E[visible].min()) <= 1e-9 * (E.max() - E.min())),
        missed_bins=int(np.sum(nonempty & ~np.isfinite(dos.log_g))),
        log_g_err=float(np.max(np.abs(dos.log_g[nonempty] - same_bins.log_g[nonempty]))),
        v_err_mc=float(np.max(np.abs(v_hat - same_bins.log_rank(E[visible])))),
        v_err_total=float(np.max(np.abs(v_hat - exact_v[visible]))) if not hidden else float("nan"),
        flatness=dos.flatness, acceptance_rate=dos.acceptance_rate)


# ---------------------------------------------------------------- gap phase


def variants(F: int, stage: str) -> list[dict]:
    out: list[dict] = []
    dos = F >= MIN_STATES_DOS
    if stage == "core":
        out += [dict(family="exact", transform=t) for t in ("std", "a=1", "pow.5", "pow.25")]
        if dos:
            out.append(dict(family="binned", transform="a=1", m=N_REGIONS))
            out += [dict(family="samc", transform="a=1", budget=BUDGETS[0], seed=s) for s in range(GAP_SEEDS)]
            out.append(dict(family="tail", transform="a=1", m=N_REGIONS, b=TAIL_BINS))
            out += [dict(family="tail-samc", transform="a=1", budget=BUDGETS[0], seed=s, b=TAIL_BINS)
                    for s in range(TAIL_SEEDS)]
            out += [dict(family="trunc", transform="a=1", d=d, rule="linear") for d in HIDDEN if F >= 10 * d]
            out += [dict(family="trunc", transform="a=1", d=d, rule="flat") for d in HIDDEN[:2]
                    if F >= 10 * d and (d == 10 or F <= FLAT_MAX_STATES_D100)]
    elif stage == "tailK":
        if dos:
            out += [dict(family="tail", transform="a=1", m=N_REGIONS, K=K) for K in TAIL_STATES]
            out += [dict(family="tail-samc", transform="a=1", budget=BUDGETS[0], seed=s, K=K) for K in TAIL_STATES
                    for s in range(ARCHIVE_SEEDS)]
    else:
        out += [dict(family="exact", transform=t) for t in ("a=0.5", "a=0.3", "linrank", "threshold")]
        if dos:
            out += [dict(family="binned", transform=t, m=N_REGIONS) for t in ("a=0.5", "a=0.3")]
            out += [dict(family="binned", transform="a=1", m=m) for m in (25, 400)]
            out += [dict(family="samc", transform=t, budget=BUDGETS[0], seed=s) for t in ("a=0.5", "a=0.3")
                    for s in range(GAP_SEEDS)]
            out += [dict(family="samc", transform="a=1", budget=b, seed=s) for b in BUDGETS[1:]
                    for s in range(GAP_SEEDS)]
            out += [dict(family="trunc-samc", transform="a=1", budget=BUDGETS[0], seed=s, d=d, rule="linear")
                    for d in HIDDEN if F >= 10 * d for s in range(TRUNC_SEEDS)]
            out += [dict(family="trunc-samc", transform="a=1", budget=BUDGETS[0], seed=s, d=10, rule="flat")
                    for s in range(TRUNC_SEEDS) if F >= 100]
    return out


def transformed(variant: dict, name: str, E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(f, f_exact): the variant's cost in [0, 1] and the exact-DOS cost with the same alpha (for the Weyl check)."""
    t = variant["transform"]
    family = variant["family"]
    if family == "exact":
        f = {"std": T.scale_to_unit, "pow.5": lambda e: T.concave_power(e, 0.5),
             "pow.25": lambda e: T.concave_power(e, 0.25), "linrank": T.linear_rank,
             "threshold": T.threshold_oracle}.get(t, lambda e: T.multicanonical(e, ALPHAS[t]))(E)
        return f, f
    alpha = ALPHAS[t]
    exact = T.multicanonical(E, alpha)
    if family == "binned":
        return exact_binned(E, n_regions=variant["m"]).transform(E, alpha), exact
    if family == "tail":
        size = dict(tail_states=variant["K"]) if "K" in variant else dict(tail_bins=variant["b"])
        return exact_binned(E, n_regions=variant["m"], **size).transform(E, alpha), exact
    if family == "tail-samc":
        dos = load_dos(archive_file(name, variant["budget"], variant["seed"], variant["K"]) if "K" in variant else
                       census_file(name, variant["budget"], variant["seed"], variant["b"]))
        return dos.transform(E, alpha), exact
    if family == "trunc":
        dos = exact_binned(E, n_regions=N_REGIONS, e_floor=cutoff(E, variant["d"]))
        return dos.transform(E, alpha, below=variant["rule"]), exact
    hidden = variant.get("d", 0)
    dos = load_dos(samc_file(name, variant["budget"], variant["seed"], hidden))
    return dos.transform(E, alpha, below=variant.get("rule", "flat")), exact


def run_gap(path: str, name: str, mixer: str, variant: dict, factored: bool = True) -> dict:
    t0 = time.time()
    _, _, E = enumerated(path)
    HM = mixer_hamiltonian(path, mixer, factored)
    f, f_exact = transformed(variant, name, E)
    D = int(np.sum(f <= f.min() + 1e-12)) if variant.get("rule") == "flat" else 1
    if D > FLAT_MAX_BAND:
        return dict(name=name, mixer=mixer, **variant, D=D, gap=None, s=None, final_gap=None, f_err=None,
                    seconds=round(time.time() - t0, 1))
    r = minimum_gap(HM, f) if D == 1 else minimum_band_gap(HM, f, D)
    return dict(name=name, mixer=mixer, **variant, D=D, gap=r.gap, s=r.s, final_gap=r.final_gap,
                f_err=float(np.max(np.abs(f - f_exact))), seconds=round(time.time() - t0, 1),
                grid_gaps=[float(f"{x:.6g}") for x in r.grid_gaps])  # on GRID_S: the interior minimum later


# ---------------------------------------------------------------- driver


def key(row: dict, fields) -> str:
    return json.dumps({f: row.get(f) for f in fields}, sort_keys=True)


GAP_KEY = ("name", "mixer", "family", "transform", "m", "budget", "seed", "d", "rule", "b", "K")
SAMC_KEY = ("name", "budget", "seed", "hidden", "census_bins", "tail_states")


def done_keys(path: Path, fields) -> set[str]:
    if not path.exists():
        return set()
    return {key(json.loads(line), fields) for line in path.read_text().splitlines() if line.strip()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("phase", choices=["samc", "census", "archive", "gaps"])
    ap.add_argument("--stage", choices=["core", "tailK", "extended"], default="core")
    ap.add_argument("--heldout", action="store_true", help="the held-out instances, into Results/e2/heldout/")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-states", type=int, default=MAX_STATES)
    ap.add_argument("--only", nargs="*", default=None, help="instance names to run (default: all)")
    ap.add_argument("--budgets", nargs="*", type=float, default=None, help="SAMC budgets to run (default: all)")
    ap.add_argument("--families", nargs="*", default=None, help="gap variants to run (default: all of the stage)")
    ap.add_argument("--ascending", action="store_true", help="smallest instances first (default: largest first)")
    args = ap.parse_args()
    global RESULTS
    if args.heldout:
        RESULTS = RESULTS / "heldout"  # forked workers inherit it
    (RESULTS / "samc").mkdir(parents=True, exist_ok=True)
    inst = e2_instances(args.max_states, heldout=args.heldout)
    if args.only:
        inst = inst[inst.name.isin(args.only)]

    if args.phase == "census":
        out = RESULTS / "samc.jsonl"
        done = done_keys(out, SAMC_KEY)
        jobs = [(r.path, r.name, s) for r in inst.itertuples() if r.F >= MIN_STATES_DOS for s in range(TAIL_SEEDS)
                if key(dict(name=r.name, budget=BUDGETS[0], seed=s, hidden=0, census_bins=TAIL_BINS), SAMC_KEY)
                not in done]
        print(f"census: {len(jobs)} runs", flush=True)
        with ProcessPoolExecutor(args.workers) as ex, out.open("a") as fh:
            futures = {ex.submit(run_census_one, *j): j for j in jobs}
            for fut in as_completed(futures):
                try:
                    fh.write(json.dumps(fut.result()) + "\n")
                    fh.flush()
                except Exception as e:
                    print(f"  FAILED {futures[fut][1]} seed {futures[fut][2]}: {e!r}", flush=True)
        print("census done", flush=True)
        return

    if args.phase == "archive":
        out = RESULTS / "samc.jsonl"
        done = done_keys(out, SAMC_KEY)
        jobs = [(r.path, r.name, s, K) for r in inst.itertuples() if r.F >= MIN_STATES_DOS
                for K in TAIL_STATES for s in range(ARCHIVE_SEEDS)
                if key(dict(name=r.name, budget=BUDGETS[0], seed=s, hidden=0, tail_states=K), SAMC_KEY) not in done]
        print(f"archive: {len(jobs)} runs", flush=True)
        with ProcessPoolExecutor(args.workers) as ex, out.open("a") as fh:
            futures = {ex.submit(run_archive_one, *j): j for j in jobs}
            for fut in as_completed(futures):
                try:
                    fh.write(json.dumps(fut.result()) + "\n")
                    fh.flush()
                except Exception as e:
                    print(f"  FAILED {futures[fut][1]} seed {futures[fut][2]} K {futures[fut][3]}: {e!r}", flush=True)
        print("archive done", flush=True)
        return

    if args.phase == "samc":
        out = RESULTS / "samc.jsonl"
        done = done_keys(out, SAMC_KEY)
        budgets = tuple(int(b) for b in args.budgets) if args.budgets else BUDGETS
        jobs = [(r.path, r.name, s) for r in inst.itertuples() for s in samc_specs(r.F, budgets)
                if key(dict(name=r.name, budget=s[0], seed=s[1], hidden=s[2]), SAMC_KEY) not in done]
        print(f"SAMC: {len(jobs)} runs", flush=True)
        with ProcessPoolExecutor(args.workers) as ex, out.open("a") as fh:
            futures = {ex.submit(run_samc_one, *j): j for j in jobs}
            for i, fut in enumerate(as_completed(futures), 1):
                try:
                    fh.write(json.dumps(fut.result()) + "\n")
                    fh.flush()
                except Exception as e:  # report and go on; the rerun picks the run up again
                    print(f"  FAILED {futures[fut][1]} {futures[fut][2]}: {e!r}", flush=True)
                if i % 100 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)} runs", flush=True)
        return

    out = RESULTS / "gaps.jsonl"
    done = done_keys(out, GAP_KEY)
    tasks = []
    for r in inst.sort_values("F", ascending=args.ascending).itertuples():
        # the gate left the complete mixer out above 5e7 stored nonzeros (Balerma, 8.9e7); kept so the gate's
        # instance set stays fixed. The held-out instances (8.6e7) use the factored mixer.
        mixers = [m for m in MIXERS if args.heldout or not (m == "complete" and r.F * r.k * (r.n - r.k) > 5e7)]
        for mixer in mixers:
            for v in variants(r.F, args.stage):
                if args.families and v["family"] not in args.families:
                    continue
                if key(dict(name=r.name, mixer=mixer, **v), GAP_KEY) not in done:
                    tasks.append((r.path, r.name, mixer, v))
    print(f"gaps ({args.stage}): {len(tasks)} searches", flush=True)
    meta = inst.set_index("name")[["kind", "n", "k", "F", "regime"]].to_dict("index")
    with ProcessPoolExecutor(args.workers) as ex, out.open("a") as fh:
        futures = {ex.submit(run_gap, *t): t for t in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except Exception as e:  # report and go on; the rerun picks the search up again
                print(f"  FAILED {futures[fut][1]} {futures[fut][2]} {futures[fut][3]}: {e!r}", flush=True)
                continue
            row = {**meta[row["name"]], **row}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if i % 25 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} searches", flush=True)


if __name__ == "__main__":
    main()
