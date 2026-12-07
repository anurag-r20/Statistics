"""Summary of E2 (Results/e2/gaps.jsonl and samc.jsonl): how much of the exact-DOS gap gain survives binning, SAMC
and truncation. Writes Results/e2/summary.md and Results/e2/per_instance.csv.

    .venv/bin/python Project/Scripts/summarize_e2.py
"""

from __future__ import annotations

import json
from pathlib import Path

import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcqaoa.instances import DATA_DIR, load_instance  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "Results" / "e2"
GRID_S = np.linspace(0.02, 0.98, 41)  # the coarse grid of the gap search (run_e2.GRID_S)


def load(name: str) -> pd.DataFrame:
    path = RESULTS / name
    return pd.DataFrame([json.loads(x) for x in path.read_text().splitlines() if x.strip()])


def label(r) -> str:
    fam, t = r["family"], r["transform"]
    if fam == "exact":
        return t if t in ("std", "pow.5", "pow.25", "linrank", "threshold") else f"exact {t}"
    if fam == "binned":
        return f"binned{'' if r.get('m') == 100 else int(r['m'])} {t}"
    if fam == "samc":
        return f"samc{int(np.log10(r['budget']))} {t}"
    if fam == "trunc":
        return f"trunc-{r['rule']} d={int(r['d'])} {t}"
    if fam == "tail":
        return f"tail{int(r['b'])} {t}"
    if fam == "tail-samc":
        return f"samc{int(np.log10(r['budget']))}-tail{int(r['b'])} {t}"
    return f"trunc-samc-{r['rule']} d={int(r['d'])} {t}"


def disconnected_pipe_graphs(g: pd.DataFrame) -> list[str]:
    """Instances whose pipe graph is disconnected. The pipe XY mixer conserves the number of sensors in each
    component, so H(s) splits into sectors whose levels cross exactly; the 'minimum gap' there is a crossing between
    sectors (zero up to the search's resolution), not an avoided crossing, and the anneal cannot leave the sector
    of the mixer's ground state."""
    out = []
    for name, kind in g[["name", "kind"]].drop_duplicates().itertuples(index=False):
        inst = load_instance(DATA_DIR / kind / f"{name}.json")
        e = np.asarray(inst.edges)
        A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(inst.n, inst.n))
        if connected_components(A, directed=False)[0] > 1:
            out.append(name)
    return sorted(out)


def geo(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.mean(np.log(x)))) if x.size else float("nan")


def interior_minimum(grid_gaps) -> float:
    """The smallest strict local minimum of the coarse gap profile away from both ends: the avoided crossing in
    the bulk of the anneal. NaN when the profile has none (it falls monotonically into the end of the anneal, so
    the bottleneck is the final gap f_(2) - f_(1))."""
    if not isinstance(grid_gaps, list):
        return float("nan")
    g = np.asarray(grid_gaps)
    inner = np.flatnonzero((g[1:-1] < g[:-2]) & (g[1:-1] < g[2:])) + 1
    return float(g[inner].min()) if inner.size else float("nan")


def per_instance(g: pd.DataFrame, value: str = "gap") -> pd.DataFrame:
    """One row per (instance, mixer): ``value`` for each variant, SAMC seeds pooled by their median."""
    g = g[g.gap.notna()].copy()
    g["variant"] = [label(r) for _, r in g.iterrows()]
    t = g.groupby(["name", "kind", "n", "k", "F", "regime", "mixer", "variant"])[value].median().unstack("variant")
    t = t.reset_index()
    t["best control"] = t[[c for c in ("pow.5", "pow.25") if c in t]].max(axis=1)
    return t


def ratio_table(t: pd.DataFrame, num: str, den: str) -> dict:
    if num not in t or den not in t:
        return dict(n=0)
    ok = t[num].notna() & t[den].notna()
    r = (t.loc[ok, num] / t.loc[ok, den]).to_numpy()
    if r.size == 0:
        return dict(n=0)
    p = wilcoxon(np.log(r)).pvalue if r.size >= 6 and np.any(r != 1) else float("nan")
    return dict(n=int(r.size), geomean=geo(r), median=float(np.median(r)), min=float(r.min()), max=float(r.max()),
                wins=int(np.sum(r > 1)), p=p)


def fmt_ratio(d: dict) -> str:
    if not d.get("n"):
        return "-"
    p = "" if not np.isfinite(d["p"]) else f", p = {d['p']:.1g}"
    return (f"{d['geomean']:.2f} (median {d['median']:.2f}, {d['min']:.2f} to {d['max']:.2f}; "
            f"above 1 on {d['wins']}/{d['n']}{p})")


def summarize() -> str:
    g, s = load("gaps.jsonl"), load("samc.jsonl")
    g["gap_in"] = [interior_minimum(x) for x in g.get("grid_gaps", pd.Series([None] * len(g)))]
    t = per_instance(g)
    t.to_csv(RESULTS / "per_instance.csv", index=False)
    t_in = per_instance(g, "gap_in")
    t_in.to_csv(RESULTS / "per_instance_interior.csv", index=False)
    t_fin = per_instance(g, "final_gap")
    lines = ["# E2: how much of the exact-DOS gap gain survives binning, SAMC and truncation", ""]
    census = s[s.census_bins.notna()] if "census_bins" in s else s.iloc[:0]
    s = s[s.census_bins.isna()] if "census_bins" in s else s

    # SAMC accuracy
    lines += ["## SAMC estimates (two stages, 100 bins, no knowledge of the optimum)", "",
              "| budget | runs | found the optimum | median / max error in log g (same bins) | "
              "median / max error in v from Monte Carlo | median / max total error in v |",
              "|---|---|---|---|---|---|"]
    for b, x in s[s.hidden == 0].groupby("budget"):
        lines.append(f"| {b:.0e} | {len(x)} | {x.found_lowest.mean():.1%} | {x.log_g_err.median():.3f} / "
                     f"{x.log_g_err.max():.3f} | {x.v_err_mc.median():.4f} / {x.v_err_mc.max():.4f} | "
                     f"{x.v_err_total.median():.4f} / {x.v_err_total.max():.4f} |")
    lines.append("")
    if len(census):
        lines += [f"Census of the lowest {int(census.census_bins.iloc[0])} bins (stage 2 of the B = 1e7 runs): "
                  f"complete in {census.census_complete.mean():.0%} of {len(census)} runs "
                  f"({census.census.median():.0f} states median, {census.census.max():.0f} max); the chain "
                  f"matches the run without a census in {census.chain_matches_plain.mean():.0%}.", ""]

    # the gate
    split = disconnected_pipe_graphs(g)
    for mixer in ("complete", "pipe"):
        m = t[(t.mixer == mixer) & t.get("binned a=1", pd.Series(dtype=float)).notna()]
        if mixer == "pipe":
            m = m[~m.name.isin(split)]
        if m.empty:
            continue
        lines += [f"## Gate comparisons, {mixer} mixer ({len(m)} instances with at least 500 states)", ""]
        if mixer == "pipe" and split:
            lines += [f"Left out: {', '.join(split)}, whose pipe graph is disconnected, so the pipe mixer conserves the "
                      "sensors in each component and the levels of different sectors cross exactly (gaps of 1e-9 "
                      "to 1e-7, the search's resolution, for every cost).", ""]
        lines += [
                  "Geometric mean of gap ratios across instances (paired Wilcoxon signed-rank test on log ratios).", "",
                  "| ratio | value |", "|---|---|"]
        rows = [("binned a=1 / exact a=1 (binning)", "binned a=1", "exact a=1"),
                ("samc7 a=1 / exact a=1 (binning + Monte Carlo)", "samc7 a=1", "exact a=1"),
                ("exact a=1 / standard", "exact a=1", "std"),
                ("samc7 a=1 / standard", "samc7 a=1", "std"),
                ("exact a=1 / best control", "exact a=1", "best control"),
                ("samc7 a=1 / best control", "samc7 a=1", "best control"),
                ("tail5 a=1 / exact a=1 (binning with an exact tail)", "tail5 a=1", "exact a=1"),
                ("samc7-tail5 a=1 / exact a=1 (SAMC with a census)", "samc7-tail5 a=1", "exact a=1"),
                ("samc7-tail5 a=1 / standard", "samc7-tail5 a=1", "std"),
                ("samc7-tail5 a=1 / best control", "samc7-tail5 a=1", "best control")]
        rows += [(f"trunc-linear d={d} / exact a=1", f"trunc-linear d={d} a=1", "exact a=1") for d in (10, 100, 1000)]
        rows += [(f"trunc-linear d={d} / best control", f"trunc-linear d={d} a=1", "best control")
                 for d in (10, 100, 1000)]
        rows += [(f"trunc-linear d={d} / standard", f"trunc-linear d={d} a=1", "std") for d in (10, 100, 1000)]
        rows += [(f"trunc-flat d={d} (gap above the band) / exact a=1", f"trunc-flat d={d} a=1", "exact a=1")
                 for d in (10, 100)]
        for name, num, den in rows:
            lines.append(f"| {name} | {fmt_ratio(ratio_table(m, num, den))} |")
        lines.append("")
        m_in = t_in.set_index(["name", "mixer"]).loc[m.set_index(["name", "mixer"]).index].reset_index()
        m_fin = t_fin.set_index(["name", "mixer"]).loc[m.set_index(["name", "mixer"]).index].reset_index()
        lines += [f"Interior minimum (smallest strict local minimum of the 41-point profile; instances where both "
                  f"variants have one) and final gap f_(2) - f_(1), {mixer} mixer:", "",
                  "| ratio | interior minimum | final gap |", "|---|---|---|"]
        for name, num, den in rows[:10] + [r for r in rows if r[0].startswith("trunc-linear") and "/ exact" in r[0]]:
            lines.append(f"| {name} | {fmt_ratio(ratio_table(m_in, num, den))} | "
                         f"{fmt_ratio(ratio_table(m_fin, num, den))} |")
        lines.append("")
        for regime, x in m.groupby(m.regime.where(m.regime == "binding", "slack or tied")):
            lines.append(f"* {regime} ({len(x)} instances): samc7 / exact {fmt_ratio(ratio_table(x, 'samc7 a=1', 'exact a=1'))}; "
                         f"samc7 / standard {fmt_ratio(ratio_table(x, 'samc7 a=1', 'std'))}; "
                         f"samc7-tail5 / standard {fmt_ratio(ratio_table(x, 'samc7-tail5 a=1', 'std'))}")
        lines.append("")
        cols = [c for c in ("std", "best control", "exact a=1", "binned a=1", "samc7 a=1", "tail5 a=1",
                            "samc7-tail5 a=1", "trunc-linear d=10 a=1",
                            "trunc-linear d=100 a=1", "trunc-linear d=1000 a=1", "trunc-flat d=10 a=1") if c in m]
        lines += [f"Per instance ({mixer} mixer), minimum gap:", "",
                  "| instance | n | k | states | " + " | ".join(cols) + " |", "|---" * (len(cols) + 4) + "|"]
        for _, r in m.sort_values("F").iterrows():
            short = r["name"].replace("synthetic_wdn_", "syn_").replace("wdn_", "")
            lines.append(f"| {short} | {r.n} | {r.k} | {r.F} | " +
                         " | ".join("-" if pd.isna(r[c]) else f"{r[c]:.2e}" for c in cols) + " |")
        lines.append("")

    # where the minimum sits, and the Weyl bound
    ex = g[(g.family == "exact") & (g["transform"] == "a=1")]
    lines += ["## Where the minimum gap sits", "",
              "| variant | mixer | median s of the minimum | share with the minimum at s > 0.9 | "
              "share with no interior local minimum |", "|---|---|---|---|---|"]
    gg = g[g.gap.notna()].copy()
    gg["variant"] = [label(r) for _, r in gg.iterrows()]
    for v in ("std", "exact a=1", "binned a=1", "samc7 a=1", "tail5 a=1", "samc7-tail5 a=1", "trunc-linear d=10 a=1",
              "trunc-linear d=100 a=1", "trunc-linear d=1000 a=1"):
        for mixer, x in gg[gg.variant == v].groupby("mixer"):
            lines.append(f"| {v} | {mixer} | {x.s.median():.3f} | {np.mean(x.s > 0.9):.0%} | "
                         f"{np.mean(x.gap_in.isna()):.0%} |")
    lines.append("")
    est = g[g.family.isin(["binned", "samc", "tail", "tail-samc"]) & (g["transform"] == "a=1")].merge(
        ex[["name", "mixer", "gap"]].rename(columns={"gap": "exact_gap"}), on=["name", "mixer"])
    if len(est):
        dev = np.abs(est.gap - est.exact_gap)
        bound = 2 * est.f_err
        lines += ["## The robustness bound of Section 2.6 (Weyl)", "",
                  f"|gap(estimate) - gap(exact)| <= 2 ||f-hat - f||_inf holds on {np.mean(dev <= bound + 1e-12):.1%} "
                  f"of {len(est)} binned, SAMC and exact-tail searches (alpha = 1); the median deviation is "
                  f"{np.median(dev / bound):.1%} of the bound.", ""]
    _ = ex
    return "\n".join(lines)


if __name__ == "__main__":
    text = summarize()
    (RESULTS / "summary.md").write_text(text + "\n")
    print(text)
