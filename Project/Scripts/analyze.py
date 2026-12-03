"""
Analysis of the saved evaluation outputs (numpy only; no GPU needed).

Reads every <out-root>/eval/<model>/<method>/<cell>.npz and writes to
<out-root>/analysis/<model>/:

  metrics.json      per method, cell and test set: accuracy, NLL, Brier, ECE, AURC, selective error
                    at 80/90% coverage, and answer/abstain at thresholds fixed on the tune split
                    (fraction answered, error among answered), plus high-confidence error counts.
  prefix.json       the same headline metrics for the M-prefix averages p_bar_M, M = 1, 2, 4, ..., 32.
  paired.json       paired question-level bootstrap of method - baseline (baselines: lora, lora_ts)
                    within each (training size, data seed), on each test set.
  across_seed.json  mean, SD and count over data seeds of each metric (chain 0 only).
  diagnostics.json  predictive-space chain diagnostics: for each multi-draw run, the trace of
                    log p_m(y_i | x_i) over draws m for every question i gives a lag-1
                    autocorrelation and an ESS per question; split-R-hat per question across
                    chains that share the training data (same method, size and data seed,
                    different chain index). R-hat is NOT computed across data seeds, whose
                    posteriors differ.

With --select-pilot, also chooses (sigma0, eps) among the pilot SGLD runs (tag prefix "pilot_")
by the tune-subset NLL of their draw-averaged predictive, ignoring diverged runs, and writes
<out-root>/pilot/<model>/selected.json. No test labels are used for this choice.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import common
import metrics
import numpy as np
from diagnostics import autocorrelation, ess, split_rhat
from eval_io import load_eval, mean_probs

TEST_SETS = ("sciq", "arc_easy", "arc_challenge", "openbookqa")
PREFIXES = (1, 2, 4, 8, 16, 32)
BASELINES = ("lora", "lora_ts")
BOOT_METRICS = {"accuracy": metrics.accuracy, "nll": metrics.nll, "brier": metrics.brier, "aurc": metrics.aurc}
EPS = 1e-12


def cell_key(meta: dict):
    return (meta.get("train_size"), meta.get("seed"))


def headline(p, y) -> dict:
    return {"accuracy": metrics.accuracy(p, y), "nll": metrics.nll(p, y), "brier": metrics.brier(p, y),
            "ece": metrics.ece(p, y), "aurc": metrics.aurc(p, y)}


def record_metrics(rec: dict, coverages=(0.8, 0.9), confident: float = 0.9) -> list:
    rows = []
    meta, sets = rec["meta"], rec["sets"]
    tune_p = mean_probs(sets["tune"]["probs"]) if "tune" in sets else None
    taus = {c: metrics.threshold_for_coverage(tune_p, c) for c in coverages} if tune_p is not None else {}
    for name in TEST_SETS:
        if name not in sets:
            continue
        p, y = mean_probs(sets[name]["probs"]), sets[name]["labels"]
        row = {"method": meta["method"], "cell": meta["cell"], "train_size": meta.get("train_size"),
               "seed": meta.get("seed"), "chain": meta.get("chain", 0), "set": name,
               "n_states": int(sets[name]["probs"].shape[0]), **metrics.summary(p, y, coverages)}
        for c, tau in taus.items():
            sel = metrics.selective_at_threshold(p, y, tau)
            row[f"tuned{c:g}_threshold"] = tau
            row[f"tuned{c:g}_frac_answered"] = sel["frac_answered"]
            row[f"tuned{c:g}_error_answered"] = sel["error_answered"]
        hc = metrics.high_confidence_errors(p, y, confident)
        row[f"n_conf>={confident:g}"] = hc["n_confident"]
        row[f"n_conf>={confident:g}_wrong"] = hc["n_confident_wrong"]
        for k in ("eval_seconds", "peak_memory_mb"):
            row[k] = meta.get(k)
        rows.append(row)
    return rows


def prefix_rows(rec: dict) -> list:
    rows, meta = [], rec["meta"]
    for name in TEST_SETS:
        if name not in rec["sets"]:
            continue
        probs, y = rec["sets"][name]["probs"], rec["sets"][name]["labels"]
        for m in PREFIXES:
            if m > probs.shape[0]:
                break
            rows.append({"method": meta["method"], "cell": meta["cell"], "train_size": meta.get("train_size"),
                         "seed": meta.get("seed"), "chain": meta.get("chain", 0), "set": name, "M": m,
                         **headline(mean_probs(probs, m), y)})
    return rows


def correct_logprob_traces(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """(M, n) log p_m(y_i | x_i) for every state m and question i."""
    return np.log(np.clip(probs[:, np.arange(len(labels)), labels], EPS, None))


def chain_diagnostics(rec: dict) -> dict:
    out = {}
    for name in ("tune", *TEST_SETS):
        if name not in rec["sets"]:
            continue
        probs, y = rec["sets"][name]["probs"], rec["sets"][name]["labels"]
        if probs.shape[0] < 4:
            continue
        tr = correct_logprob_traces(probs, y)
        moving = tr.std(axis=0) > 1e-9
        e = ess(tr[None]) if moving.any() else np.array([])
        ac1 = autocorrelation(tr[None])[1] if moving.any() else np.array([])
        argmax = probs.argmax(axis=2)
        out[name] = {
            "n_draws": int(probs.shape[0]), "frac_questions_moving": float(moving.mean()),
            "ess_median": float(np.nanmedian(e[moving])) if moving.any() else None,
            "ess_min": float(np.nanmin(e[moving])) if moving.any() else None,
            "lag1_autocorr_median": float(np.nanmedian(ac1[moving])) if moving.any() else None,
            "consecutive_answer_changes": float(np.mean(argmax[1:] != argmax[:-1])),
            "frac_questions_answer_ever_changes": float(np.mean((argmax != argmax[:1]).any(axis=0))),
        }
    return out


def rhat_across_chains(recs: list) -> dict:
    out = {}
    m = min(r["sets"]["tune"]["probs"].shape[0] for r in recs if "tune" in r["sets"])
    for name in ("tune", *TEST_SETS):
        if not all(name in r["sets"] for r in recs):
            continue
        y = recs[0]["sets"][name]["labels"]
        chains = np.stack([correct_logprob_traces(r["sets"][name]["probs"][:m], y) for r in recs])
        rh = split_rhat(chains)
        ok = np.isfinite(rh)
        out[name] = {"n_chains": len(recs), "n_draws": int(m), "rhat_median": float(np.median(rh[ok])),
                     "rhat_max": float(np.max(rh[ok])), "frac_rhat>1.1": float(np.mean(rh[ok] > 1.1)),
                     "frac_rhat>1.01": float(np.mean(rh[ok] > 1.01))}
    return out


def paired_rows(records: list, n_boot: int) -> list:
    rows = []
    frozen = [r for r in records if r["meta"]["method"] == "frozen"]
    by_cell = defaultdict(list)
    for r in records:
        if r["meta"].get("chain", 0) == 0 and r["meta"]["method"] != "frozen":
            by_cell[cell_key(r["meta"])].append(r)
    for key, recs in by_cell.items():
        recs = recs + frozen
        base = {r["meta"]["method"]: r for r in recs if r["meta"]["method"] in BASELINES}
        for bname, b in base.items():
            for r in recs:
                if r is b:
                    continue
                for name in TEST_SETS:
                    if name not in r["sets"] or name not in b["sets"]:
                        continue
                    if not np.array_equal(r["sets"][name]["uids"], b["sets"][name]["uids"]):
                        raise ValueError(f"{r['path']} and {b['path']} scored different {name} questions")
                    pa, pb = mean_probs(r["sets"][name]["probs"]), mean_probs(b["sets"][name]["probs"])
                    y = b["sets"][name]["labels"]
                    for mname, f in BOOT_METRICS.items():
                        bs = metrics.paired_bootstrap(f, pa, pb, y, n_boot=n_boot, seed=546)
                        rows.append({"train_size": key[0], "seed": key[1], "set": name, "metric": mname,
                                     "method": r["meta"]["method"], "baseline": bname, **bs})
    return rows


def across_seed(rows: list) -> list:
    groups = defaultdict(list)
    for r in rows:
        if r.get("chain", 0) == 0:
            groups[(r["method"], r["train_size"], r["set"])].append(r)
    out = []
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float)) and k not in ("train_size", "seed", "chain")] if rows else []
    for (method, size, name), rs in sorted(groups.items(), key=lambda x: tuple(str(v) for v in x[0])):
        entry = {"method": method, "train_size": size, "set": name, "n_seeds": len(rs)}
        for k in keys:
            vals = np.array([r[k] for r in rs if r.get(k) is not None], dtype=float)
            if vals.size:
                entry[f"{k}_mean"] = float(np.nanmean(vals))
                entry[f"{k}_sd"] = float(np.nanstd(vals, ddof=1)) if vals.size > 1 else None
        out.append(entry)
    return out


def select_pilot(out_root: Path, model: str) -> dict | None:
    runs = []
    for meta_path in sorted((out_root / "sgld" / model).glob("pilot_*/meta.json")):
        m = common.load_json(meta_path)
        runs.append({"tag": m["tag"], "status": m["status"], "sigma0": m["sigma0"], "eps": m["eps"],
                     "diag_warm_nll": m["diag_warm_nll"], "diag_avg_nll": m["diag_avg_nll"],
                     "final_disagree_vs_warm": (m["draw_diagnostics"][-1]["disagree_vs_warm"]
                                                if m["draw_diagnostics"] else None)})
    ok = [r for r in runs if r["status"] == "done" and np.isfinite(r["diag_avg_nll"])]
    if not ok:
        return None
    best = min(ok, key=lambda r: r["diag_avg_nll"])
    sel = {"sigma0": best["sigma0"], "eps": best["eps"], "tag": best["tag"],
           "criterion": "tune-subset NLL of the draw-averaged predictive", "runs": runs}
    common.save_json(sel, out_root / "pilot" / model / "selected.json")
    return sel


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen2.5-1.5B-Instruct", help="model tag (folder name)")
    ap.add_argument("--out-root", type=Path, default=common.RESULTS_DIR)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--select-pilot", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.out_root)

    if args.select_pilot:
        sel = select_pilot(root, args.model)
        print("pilot selection:", None if sel is None else {k: sel[k] for k in ("sigma0", "eps", "tag")})
        return sel

    paths = sorted((root / "eval" / args.model).glob("*/*.npz"))
    records = [load_eval(p) for p in paths]
    if not records:
        raise SystemExit(f"no evaluation files under {root / 'eval' / args.model}")
    rows, prefix, diag = [], [], []
    for rec in records:
        rows += record_metrics(rec)
        prefix += prefix_rows(rec)
        if rec["sets"].get("tune", {}).get("probs", np.zeros((1,))).shape[0] >= 4:
            diag.append({"method": rec["meta"]["method"], "cell": rec["meta"]["cell"],
                         "train_size": rec["meta"].get("train_size"), "seed": rec["meta"].get("seed"),
                         "chain": rec["meta"].get("chain", 0), "within_chain": chain_diagnostics(rec)})
    groups = defaultdict(list)
    for rec in records:
        if rec["sets"].get("tune", {}).get("probs", np.zeros((1,))).shape[0] >= 4:
            groups[(rec["meta"]["method"],) + cell_key(rec["meta"])].append(rec)
    rhat = [{"method": k[0], "train_size": k[1], "seed": k[2], "chains": [r["meta"].get("chain") for r in v],
             "across_chains": rhat_across_chains(v)}
            for k, v in groups.items() if len({r["meta"].get("chain") for r in v}) > 1]

    out = root / "analysis" / args.model
    common.save_json(rows, out / "metrics.json")
    common.save_json(prefix, out / "prefix.json")
    common.save_json(paired_rows(records, args.n_boot), out / "paired.json")
    common.save_json(across_seed(rows), out / "across_seed.json")
    common.save_json({"within_chain": diag, "rhat": rhat}, out / "diagnostics.json")

    print(f"{'method':14s} {'n':>5s} {'seed':>4s} {'set':14s} {'acc':>6s} {'nll':>6s} {'brier':>6s} {'ece':>6s} {'err@0.8':>7s}")
    for r in sorted(rows, key=lambda r: (str(r["train_size"]), str(r["seed"]), r["set"], r["method"])):
        print(f"{r['method']:14s} {str(r['train_size']):>5s} {str(r['seed']):>4s} {r['set']:14s} "
              f"{r['accuracy']:6.3f} {r['nll']:6.3f} {r['brier']:6.3f} {r['ece']:6.3f} {r['selective_error@0.8']:7.3f}")
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
