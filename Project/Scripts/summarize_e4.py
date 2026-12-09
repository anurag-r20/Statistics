"""Summary tables for the noisy simulation of E4 (Results/e4/summary.md) from the rows of run_e4_sim.py.

    .venv/bin/python Project/Scripts/summarize_e4.py

Instances are split by regime (Results/thresholds: slack when rho* < 0, so the penalty arm's best rho is 0 and its
circuit is unconstrained QAOA on C). Ratios to the standard arm are paired over instances (geometric mean). The
uniform baseline is the P_opt of drawing x uniformly from F_k, (number of optima) / |F_k|; each noisy post-selected
P_opt is tested against it with a one-sided binomial test on the post-selected shots.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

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


def paired_rows(dr: pd.DataFrame, hit_col: str, shot_col: str, rng: np.random.Generator) -> list[list]:
    """Each arm over the standard arm, paired by (block, instance), so arms are compared within one job."""
    rows = []
    for p in sorted(dr.p.unique()):
        dp = dr[dr.p == p].assign(unit=lambda x: x.block.astype(str) + "|" + x.name)
        units = sorted(dp.unit.unique())
        draws = {}
        for a in ARMS:
            x = dp[dp.arm == a].set_index("unit").loc[units]
            hits, shots = x[hit_col].to_numpy(), x[shot_col].to_numpy()
            draws[a] = (smoothed(hits, shots), boot_post(hits, shots, rng))
        for a in ARMS[1:]:
            point = draws[a][0] / draws["std"][0]
            gm = np.exp(np.mean(np.log(draws[a][1] / draws["std"][1]), axis=0))
            lo, hi = np.percentile(gm, [2.5, 97.5])
            rows.append([a, p, geo_text(point), f"{lo:.2f} to {hi:.2f}"])
    return rows


def hardware_lines(sim: pd.DataFrame, t: pd.DataFrame) -> list[str]:
    """Block results on the device against the noisy simulation of the same circuits, by regime."""
    h = pd.read_json(RESULTS / "hardware.jsonl", lines=True)
    h["uniform"] = h.name.map(uniform_baseline(h.name.unique()))
    h["post_shots"] = np.round(h.hw_feasible_fraction * h.shots).astype(int)
    h["post_hits"] = np.round(h.hw_p_opt_post * h.post_shots).astype(int)
    h["all_hits"] = np.round(h.hw_p_opt * h.shots).astype(int)
    h["p_vs_uniform"] = [binomtest(k, m, q, alternative="greater").pvalue if m else np.nan
                         for k, m, q in zip(h.post_hits, h.post_shots, h.uniform)]
    s = sim.set_index(["name", "arm", "p"])
    key = list(zip(h.name, h.arm, h.p))
    h["sim_post"] = s.loc[key, "noisy_p_opt_post"].to_numpy()
    h["sim_feas"] = s.loc[key, "noisy_feasible_fraction"].to_numpy()
    usage = h.groupby("job_id").qpu_seconds_job.first()
    lines = ["## Hardware", "",
             f"Backend {', '.join(sorted(h.backend.unique()))}, block(s) {', '.join(map(str, sorted(h.block.unique())))}: "
             f"{len(h)} circuits of {int(h.shots.iloc[0])} shots in {h.job_id.nunique()} jobs, "
             f"{usage.sum():.0f} QPU seconds charged to the jobs ({usage.min():.0f} to {usage.max():.0f} a job). "
             "M3: readout-mitigated quasi-probabilities, projected to the nearest probability distribution.", ""]
    rng = np.random.default_rng(546)
    for regime, dr in h.groupby("regime"):
        lines += [f"### {regime.capitalize()} instances ({dr.name.nunique()})", "",
                  "Medians over instances. Post: shots with |x| = k only. Beats uniform: one-sided binomial p < 0.01 "
                  "on the raw post-selected shots. Device / sim: hardware over the noisy simulation of the same "
                  "circuit (fake_fez).", ""]
        rows = []
        for (a, p), x in dr.groupby(["arm", "p"]):
            rows.append([a, p, f"{x.hw_feasible_fraction.median():.2f}", f"{x.sim_feas.median():.2f}",
                         f"{x.hw_p_opt_post.median():.3f}", f"{x.hwm3_p_opt_post.median():.3f}",
                         f"{x.sim_post.median():.3f}", f"{(x.hw_p_opt_post / x.sim_post).median():.2f}",
                         f"{(x.hw_p_opt_post / x.uniform).median():.1f}",
                         f"{int((x.p_vs_uniform < 0.01).sum())}/{len(x)}",
                         f"{x.hw_approx_ratio_post.median():.3f}"])
        lines += table(["arm", "p", "feasible fraction", "sim feasible fraction", "P_opt post", "P_opt post (M3)",
                        "sim P_opt post", "device / sim", "post / uniform", "beats uniform", "approx. ratio post"],
                       rows)
        lines += ["Post-selected P_opt over the standard arm on the device, paired over instances and blocks (geometric "
                  "mean of ratios of (hits + 1/2) / (post-selected shots + 1); 95% shot-bootstrap interval of the "
                  f"geometric mean, {BOOT} draws):", ""] + \
            table(["arm", "p", "ratio", "95% interval"], paired_rows(dr, "post_hits", "post_shots", rng))
        lines += ["P_opt over all shots (what a time to solution counts) over the standard arm on the device, the "
                  "same way:", ""] + \
            table(["arm", "p", "ratio", "95% interval"], paired_rows(dr, "all_hits", "shots", rng))
        per = dr.pivot_table(index="name", columns=["arm", "p"], values="hw_p_opt_post")
        lines += ["Device post-selected P_opt per instance (uniform baseline in the last column):", ""] + \
            table(["instance"] + [f"{a} p={p}" for a, p in per.columns] + ["uniform"],
                  [[n.replace("synthetic_wdn_", "syn_")] + [f"{v:.3f}" for v in row] +
                   [f"{dr[dr.name == n].uniform.iloc[0]:.4f}"] for n, row in per.iterrows()])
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
    if (RESULTS / "hardware.jsonl").exists():
        lines += hardware_lines(d, t)
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
