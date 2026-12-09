"""Summary tables for E4 (Results/e4/summary.md): the noisy simulation (run_e4_sim.py) and the hardware blocks
(run_e4_hw.py).

    .venv/bin/python Project/Scripts/summarize_e4.py

Instances are split by regime (Results/thresholds: slack when rho* < 0, so the penalty arm's best rho is 0 and its
circuit is unconstrained QAOA on C). Ratios to the standard arm are paired over instances (geometric mean). The
uniform baseline is the P_opt of drawing x uniformly from F_k, (number of optima) / |F_k|; each noisy post-selected
P_opt is tested against it with a one-sided binomial test on the post-selected shots.

Each hardware block is compared with the noisy simulation of the same circuits on its own device's noise model
(noisy_sim.jsonl for fake_fez, noisy_sim_fake_<device>.jsonl for the others). Within a block the arms of an
instance share one job, so arm / standard ratios are paired within a job, and their shot-bootstrap intervals hold
the device fixed. Between blocks the calibration and the qubit layout change; Cochran's Q over all (regime, depth,
arm) cells tests whether the blocks differ by more than shot noise, and the blocks are pooled with a random effect
whose variance tau^2, shared by all cells, is the DerSimonian-Laird moment estimate summed over cells.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcqaoa.feasible import FeasibleSpace, feasible_costs  # noqa: E402
from mcqaoa.instances import DATA_DIR, load_instance  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "Results" / "e4"
THRESHOLDS = ROOT / "Results" / "thresholds" / "thresholds.csv"
ARMS = ("std", "logrank", "sqrt", "std-cvar", "penalty")


def table(header, rows) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(c) for c in row) + " |" for row in rows] + [""]


def geo_text(r) -> str:
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r) & (r > 0)]
    if not r.size:
        return "-"
    return f"{np.exp(np.mean(np.log(r))):.2f} ({int(np.sum(r > 1))}/{r.size} above 1)"


def uniform_baseline(names) -> pd.Series:
    t = pd.read_csv(THRESHOLDS).set_index("name")
    out = {}
    for name in names:
        inst = load_instance(DATA_DIR / t.loc[name, "kind"] / f"{name}.json")
        E = feasible_costs(inst, FeasibleSpace(inst.n, inst.k))
        out[name] = float(np.sum(E <= E.min() + 1e-9 * (E.max() - E.min())) / E.size)
    return pd.Series(out)


BOOT = 4000  # shot-bootstrap draws for the hardware intervals


def smoothed(hits, shots):
    """(h + 1/2) / (m + 1): post-selected P_opt with half a count added, so a zero count gives no zero ratio."""
    return (np.asarray(hits) + 0.5) / (np.asarray(shots) + 1.0)


def boot_post(hits: np.ndarray, shots: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Shot bootstrap of the smoothed post-selected P_opt, BOOT draws per circuit, with the post-selected shot
    count m held fixed: h* ~ Binomial(m, smoothed(h, m))."""
    draws = rng.binomial(shots[:, None], smoothed(hits, shots)[:, None], size=(len(hits), BOOT))
    return smoothed(draws, shots[:, None])


def block_cells(dr: pd.DataFrame, hit_col: str, shot_col: str, rng: np.random.Generator) -> dict[str, dict]:
    """One block at one depth: each arm over the standard arm, paired by instance (one job), as the log of the
    geometric mean of smoothed ratios, its shot-bootstrap sd and 95% interval, and how many instances are above 1."""
    units = sorted(dr.name.unique())
    draws = {}
    for a in ARMS:
        x = dr[dr.arm == a].set_index("name").loc[units]
        hits, shots = x[hit_col].to_numpy(), x[shot_col].to_numpy()
        draws[a] = (smoothed(hits, shots), boot_post(hits, shots, rng))
    out = {}
    for a in ARMS[1:]:
        point = draws[a][0] / draws["std"][0]
        logs = np.mean(np.log(draws[a][1] / draws["std"][1]), axis=0)
        out[a] = dict(y=float(np.mean(np.log(point))), se=float(logs.std()), above=int(np.sum(point > 1)),
                      n=len(point), lo=float(np.exp(np.percentile(logs, 2.5))),
                      hi=float(np.exp(np.percentile(logs, 97.5))))
    return out


def random_effects(cells: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Pool the blocks of each (regime, p, arm) cell with a between-block variance tau^2 shared by all cells (three
    blocks are too few to estimate it per cell): the DerSimonian-Laird moment estimate from Cochran's Q summed over
    cells, Q = sum_cells sum_b w_b (y_b - ybar_w)^2 with w_b = 1 / se_b^2, which is chi-square on sum (blocks - 1)
    degrees of freedom when tau^2 = 0."""
    Q = df = C = 0.0
    for _, g in cells.groupby(["regime", "p", "arm"]):
        w = 1 / g.se ** 2
        yw = (w * g.y).sum() / w.sum()
        Q += (w * (g.y - yw) ** 2).sum()
        df += len(g) - 1
        C += w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q - df) / C) if C else 0.0
    rows = []
    for (reg, p, a), g in cells.groupby(["regime", "p", "arm"]):
        w = 1 / (g.se ** 2 + tau2)
        m, sd = (w * g.y).sum() / w.sum(), 1 / np.sqrt(w.sum())
        rows.append(dict(regime=reg, p=p, arm=a, est=np.exp(m), lo=np.exp(m - 1.96 * sd), hi=np.exp(m + 1.96 * sd)))
    return pd.DataFrame(rows), dict(Q=Q, df=int(df), p=float(chi2.sf(Q, df)) if df else float("nan"),
                                    tau=float(np.sqrt(tau2)), se=float(cells.se.median()))


def hardware_lines(sims: pd.DataFrame) -> list[str]:
    """The hardware blocks against the noisy simulation of the same circuits on each block's own device, block by
    block and pooled over blocks, by regime."""
    h = pd.read_json(RESULTS / "hardware.jsonl", lines=True)
    h["device"] = h.backend.str.replace("ibm_", "fake_", regex=False)
    h["uniform"] = h.name.map(uniform_baseline(h.name.unique()))
    h["post_shots"] = np.round(h.hw_feasible_fraction * h.shots).astype(int)
    h["post_hits"] = np.round(h.hw_p_opt_post * h.post_shots).astype(int)
    h["all_hits"] = np.round(h.hw_p_opt * h.shots).astype(int)
    h["p_vs_uniform"] = [binomtest(k, m, q, alternative="greater").pvalue if m else np.nan
                         for k, m, q in zip(h.post_hits, h.post_shots, h.uniform)]
    s = sims.set_index(["name", "arm", "p", "device"])
    key = list(zip(h.name, h.arm, h.p, h.device))
    h["sim_post"] = s.loc[key, "noisy_p_opt_post"].to_numpy()
    h["sim_feas"] = s.loc[key, "noisy_feasible_fraction"].to_numpy()
    h["xy"] = h.arm != "penalty"
    jobs = pd.read_json(RESULTS / "ibm_jobs.jsonl", lines=True)
    when = jobs[~jobs.local.astype(bool)].groupby("block").time.min()
    blocks = sorted(h.block.unique())
    name_of = {b: f"{h[h.block == b].backend.iloc[0]} {str(when[b])[:10]}" for b in blocks}

    lines = ["## Hardware", "",
             "M3: readout-mitigated quasi-probabilities, projected to the nearest probability distribution. Every "
             "block runs the same 100 circuits (rebuilt from noisy_sim.jsonl), transpiled for its device.", ""]
    rows = []
    for b, x in h.groupby("block"):
        usage = x.groupby("job_id").qpu_seconds_job.first()
        rows.append([b, x.backend.iloc[0], str(when[b])[:16], len(x), x.job_id.nunique(),
                     f"{usage.sum():.0f} ({usage.min():.0f} to {usage.max():.0f} a job)"])
    lines += table(["block", "backend", "submitted", "circuits", "jobs", "QPU seconds"], rows)

    rows = []
    for (b, reg), x in h.groupby(["block", "regime"]):
        xy, pen = x[x.xy], x[~x.xy]
        arm_feas = xy.groupby(["arm", "p"]).hw_feasible_fraction.median()
        arm_sim = xy.groupby(["arm", "p"]).sim_feas.median()
        m3 = np.abs(x.hwm3_p_opt_post / x.hw_p_opt_post - 1).replace(np.inf, np.nan)
        rows.append([b, reg, f"{arm_feas.min():.2f} to {arm_feas.max():.2f}",
                     f"{arm_sim.min():.2f} to {arm_sim.max():.2f}",
                     f"{pen.hw_feasible_fraction.median():.2f}", f"{pen.sim_feas.median():.2f}",
                     f"{(xy.hw_p_opt_post / xy.sim_post).median():.2f}",
                     f"{(pen.hw_p_opt_post / pen.sim_post).median():.2f}", f"{m3.median():.3f}"])
    lines += ["Device against the noisy simulation on its own device's noise model. Feasible fraction: medians over "
              "instances, range over the four XY arms and two depths. Device / sim: median over circuits of the "
              "post-selected P_opt ratio. M3: median relative change of post-selected P_opt.", ""] + \
        table(["block", "regime", "XY feasible", "XY feasible (sim)", "penalty feasible", "penalty feasible (sim)",
               "XY device / sim", "penalty device / sim", "M3 change"], rows)

    rows = []
    for (reg, a, p), x in h.groupby(["regime", "arm", "p"]):
        rows.append([reg, a, p] + [f"{int((g.p_vs_uniform < 0.01).sum())}/{len(g)}" for _, g in x.groupby("block")])
    lines += ["Instances whose post-selected samples beat uniform sampling of F_k (one-sided binomial p < 0.01 on "
              "the raw post-selected shots), by block:", ""] + \
        table(["regime", "arm", "p"] + [f"block {b}" for b in blocks], rows)

    k = ["name", "arm", "p"]
    by = {b: x.set_index(k).sort_index() for b, x in h.groupby("block")}
    lines += ["Block against block, the same 100 circuits (post-selected P_opt with half-count smoothing):", ""]
    for b in blocks[1:]:
        A, B = by[b], by[b - 1].loc[by[b].index]
        sa, sb = smoothed(A.post_hits, A.post_shots), smoothed(B.post_hits, B.post_shots)
        fr = A.hw_feasible_fraction / B.hw_feasible_fraction
        xy = A.index.get_level_values("arm") != "penalty"
        lines.append(f"- block {b} ({name_of[b]}) / block {b - 1} ({name_of[b - 1]}): geometric mean "
                     f"{np.exp(np.mean(np.log(sa / sb))):.2f}, rank correlation {spearmanr(sa, sb)[0]:.2f}; "
                     f"feasible fraction ratio median {np.median(fr[xy]):.2f} (XY), {np.median(fr[~xy]):.2f} "
                     f"(penalty), rank correlation {spearmanr(A.hw_feasible_fraction, B.hw_feasible_fraction)[0]:.2f}")
    lines.append("")

    rng = np.random.default_rng(546)
    fez = [b for b in blocks if h[h.block == b].backend.iloc[0] == "ibm_fez"]
    for hit, shot, what in [("post_hits", "post_shots", "Post-selected P_opt"),
                            ("all_hits", "shots", "P_opt over all shots (what a time to solution counts)")]:
        cells = pd.DataFrame([dict(regime=reg, block=b, p=p, arm=a, **c)
                              for (reg, b, p), dp in h.groupby(["regime", "block", "p"])
                              for a, c in block_cells(dp, hit, shot, rng).items()])
        pooled, het = random_effects(cells)
        _, het_fez = random_effects(cells[cells.block.isin(fez)])
        lines += [f"### {what} over the standard arm", "",
                  f"Between blocks: Cochran's Q = {het['Q']:.1f} on {het['df']} df (p = {het['p']:.2g}), common "
                  f"between-block sd tau = {het['tau']:.3f} on the log scale against a median shot-bootstrap sd of "
                  f"{het['se']:.3f}. The {len(fez)} ibm_fez blocks alone: Q = {het_fez['Q']:.1f} on {het_fez['df']} df "
                  f"(p = {het_fez['p']:.2g}), tau = {het_fez['tau']:.3f}.", "",
                  "Per block: geometric mean over instances (instances above 1) [95% shot-bootstrap interval, 4000 "
                  "draws]. Pooled: random-effects estimate [95% interval].", ""]
        for reg in sorted(h.regime.unique()):
            rows = []
            for (p, a), g in cells[cells.regime == reg].groupby(["p", "arm"]):
                pr = pooled[(pooled.regime == reg) & (pooled.p == p) & (pooled.arm == a)].iloc[0]
                rows.append([a, p] + [f"{np.exp(r.y):.2f} ({r.above}/{r.n}) [{r.lo:.2f}, {r.hi:.2f}]"
                                      for r in g.sort_values("block").itertuples()] +
                            [f"{pr.est:.2f} [{pr.lo:.2f}, {pr.hi:.2f}]"])
            lines += [f"{reg.capitalize()} instances ({h[h.regime == reg].name.nunique()}):", ""] + \
                table(["arm", "p"] + [f"block {b} ({name_of[b]})" for b in blocks] + ["pooled"], rows)

    for reg, dr in h.groupby("regime"):
        per = dr.pivot_table(index=["name", "block"], columns=["arm", "p"], values="hw_p_opt_post")
        lines += [f"Device post-selected P_opt per instance and block, {reg} (uniform baseline in the last column):",
                  ""] + table(["instance", "block"] + [f"{a} p={p}" for a, p in per.columns] + ["uniform"],
                              [[n.replace("synthetic_wdn_", "syn_"), b] + [f"{v:.3f}" for v in row] +
                               [f"{dr[dr.name == n].uniform.iloc[0]:.4f}"] for (n, b), row in per.iterrows()])
    return lines


def main() -> None:
    d = pd.read_json(RESULTS / "noisy_sim.jsonl", lines=True)
    t = pd.read_csv(THRESHOLDS).set_index("name")
    d["regime"] = d.name.map(t.regime)
    u = uniform_baseline(d.name.unique())
    d["uniform"] = d.name.map(u)
    d["post_shots"] = np.round(d.noisy_feasible_fraction * d.shots).astype(int)
    d["post_hits"] = np.round(d.noisy_p_opt_post * d.post_shots).astype(int)
    d["p_vs_uniform"] = [binomtest(h, m, q, alternative="greater").pvalue if m else np.nan
                         for h, m, q in zip(d.post_hits, d.post_shots, d.uniform)]
    lines = ["# E4: noisy simulation of the hardware circuits", "",
             f"Device model: {', '.join(sorted(d.device.unique()))}; {int(d.shots.iloc[0])} shots per circuit; "
             f"{d.name.nunique()} instances ({', '.join(f'{n} {r}' for r, n in d.groupby('regime').name.nunique().items())}).",
             ""]

    z = (d.ideal_p_opt - d.model_p_opt) / np.sqrt(d.model_p_opt * (1 - d.model_p_opt) / d.shots)
    xy = d[d.arm != "penalty"]
    lines += ["## Transpilation check", "",
              f"Noiseless Aer on the transpiled circuits against the statevector model: P_opt z-scores (binomial) "
              f"have max |z| = {np.abs(z).max():.2f}, mean {z.mean():.2f}, sd {z.std():.2f} over {len(d)} circuits; "
              f"total variation distance median {d.tvd_ideal_vs_model.median():.3f} (finite shots). The XY "
              f"circuits lose no probability out of F_k without noise (feasible fraction at least "
              f"{xy.ideal_feasible_fraction.min():.9f}).", ""]

    g = d.groupby(["arm", "p"])
    rows = [[a, p, f"{x.two_qubit_gates.median():.0f} ({x.two_qubit_gates.min()} to {x.two_qubit_gates.max()})",
             f"{x.depth.median():.0f}"] for (a, p), x in g]
    lines += ["## Transpiled size (two-qubit gates, median and range over instances; depth)", ""] + \
        table(["arm", "p", "two-qubit gates", "depth"], rows)

    for regime, dr in d.groupby("regime"):
        lines += [f"## {regime.capitalize()} instances ({dr.name.nunique()})", ""]
        rows = []
        for (a, p), x in dr.groupby(["arm", "p"]):
            rows.append([a, p, f"{x.model_p_opt.median():.3f}", f"{x.noisy_p_opt.median():.3f}",
                         f"{x.noisy_feasible_fraction.median():.3f}", f"{x.noisy_p_opt_post.median():.3f}",
                         f"{(x.noisy_p_opt_post / x.uniform).median():.1f}",
                         f"{int((x.p_vs_uniform < 0.01).sum())}/{len(x)}",
                         f"{x.model_approx_ratio.median():.3f}", f"{x.noisy_approx_ratio_post.median():.3f}"])
        lines += ["Medians over instances. Post: shots with |x| = k only. Uniform: post-selected P_opt over the "
                  "uniform baseline on F_k; beats uniform: one-sided binomial p < 0.01.", ""]
        lines += table(["arm", "p", "model P_opt", "noisy P_opt", "noisy feasible fraction", "noisy P_opt post",
                        "post / uniform", "beats uniform", "model approx. ratio", "noisy approx. ratio post"], rows)
        rows = []
        for p in sorted(dr.p.unique()):
            piv = {m: dr[dr.p == p].pivot_table(index="name", columns="arm", values=m)
                   for m in ("model_p_opt", "noisy_p_opt", "noisy_p_opt_post")}
            for a in ARMS[1:]:
                if a in piv["model_p_opt"]:
                    rows.append([a, p] + [geo_text(piv[m][a] / piv[m]["std"]) for m in piv])
        lines += ["P_opt over the standard arm, paired over instances:", ""] + \
            table(["arm", "p", "model", "noisy", "noisy post"], rows)
        per = dr.pivot_table(index="name", columns=["arm", "p"], values="noisy_p_opt_post")
        lines += ["Noisy post-selected P_opt per instance (uniform baseline in the last column):", ""] + \
            table(["instance"] + [f"{a} p={p}" for a, p in per.columns] + ["uniform"],
                  [[n.replace("synthetic_wdn_", "syn_")] + [f"{v:.3f}" for v in row] + [f"{u[n]:.4f}"]
                   for n, row in per.iterrows()])

    ret = d.assign(kept=d.noisy_p_opt_post / d.model_p_opt_post).groupby(["arm", "p"]).kept.median()
    lines += ["## How much of the model's P_opt survives the noise (noisy post-selected / model post-selected, "
              "median; for the XY arms the model is all in F_k, so its post-selected P_opt is its P_opt)", ""] + \
        table(["arm", "p", "kept"], [[a, p, f"{v:.2f}"] for (a, p), v in ret.items()])
    sims = pd.concat([d] + [pd.read_json(f, lines=True) for f in sorted(RESULTS.glob("noisy_sim_fake_*.jsonl"))])
    lines += ["## The same circuits on other noise models", "",
              "Post-selected P_opt over the standard arm, paired over instances (geometric mean, instances above 1), "
              "and the median feasible fraction of the XY arms:", ""]
    rows = []
    for (dev, reg, p), x in sims.assign(regime=sims.name.map(t.regime)).groupby(["device", "regime", "p"]):
        piv = x.pivot_table(index="name", columns="arm", values="noisy_p_opt_post")
        feas = x[x.arm != "penalty"].groupby("arm").noisy_feasible_fraction.median()
        rows.append([dev, reg, p] + [geo_text(piv[a] / piv["std"]) for a in ARMS[1:]] +
                    [f"{feas.min():.2f} to {feas.max():.2f}"])
    lines += table(["device", "regime", "p"] + list(ARMS[1:]) + ["XY feasible"], rows)
    if (RESULTS / "hardware.jsonl").exists():
        lines += hardware_lines(sims)
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
