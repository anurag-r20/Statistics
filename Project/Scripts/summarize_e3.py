"""Summary tables for E3 (Results/e3/summary.md) from the rows of run_e3.py.

    .venv/bin/python Project/Scripts/summarize_e3.py

Ratios across instances are geometric means with a paired Wilcoxon signed-rank test on the log ratios, as in E2.
P_opt comparisons use the median over training seeds within an instance before pairing across instances.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "Results" / "e3"
E2 = ROOT / "Results" / "e2"
THRESHOLDS = ROOT / "Results" / "thresholds" / "thresholds.csv"
REGIMES = pd.read_csv(THRESHOLDS).set_index("name").regime  # binding: rho* > 0; slack: rho* < 0 (Section 2.9)


def by_regime(ratios: pd.Series) -> list[str]:
    """ratio_text of a per-instance Series, for each regime."""
    reg = ratios.index.map(REGIMES)
    return [ratio_text(ratios[reg == r].values) for r in ("binding", "slack")]


def geo(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.mean(np.log(x)))) if x.size else float("nan")


def ratio_text(r) -> str:
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r) & (r > 0)]
    if not r.size:
        return "-"
    p = ""
    if r.size >= 5 and np.any(np.log(r) != 0):
        p = f", p = {wilcoxon(np.log(r)).pvalue:.2g}"
    return (f"{geo(r):.2f} (median {np.median(r):.2f}, {r.min():.2f} to {r.max():.2f}; above 1 on "
            f"{int(np.sum(r > 1))}/{r.size}{p})")


def table(header, rows) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(c) for c in row) + " |" for row in rows] + [""]


def rows_of(name: str) -> pd.DataFrame | None:
    path = RESULTS / name
    if not path.exists() or path.stat().st_size == 0:
        return None
    return pd.read_json(path, lines=True)


def exact_gaps() -> pd.Series:
    g = pd.read_json(E2 / "gaps.jsonl", lines=True)
    g = g[(g.family == "exact") & (g["transform"] == "a=1") & (g.mixer == "complete")]
    return g.groupby("name").gap.first()


def surrogate_lines() -> list[str]:
    s = rows_of("surrogate.jsonl")
    if s is None:
        return []
    s["ratio"] = s.gap / s.name.map(exact_gaps())
    base = s[s.tempered == 0]
    out = ["## Surrogates (Section 2.5): q fitted to plain SAMC and to SAMC with the tail archive", "",
           f"{base.name.nunique()} instances, {base.seed.nunique()} SAMC seeds each (B = 1e7). Minimum gap of the "
           "complete-mixer anneal with q scaled to [0, 1] on F_k, as a ratio to the exact f_1's gap (geometric mean "
           "over instances of the median over seeds).", ""]
    rows = []
    for pattern in ("pipe", "lasso", "all"):
        for est in ("plain", "K100"):
            x = base[(base.pattern == pattern) & (base.estimate == est)]
            per = x.groupby("name").ratio.median()
            rows.append([pattern, est, ratio_text(per), f"{x.r2.median():.3f} ({x.r2.min():.3f})",
                         f"{x.low_rms.median():.3f}", f"{x.argmin_optimal.mean():.0%}", f"{x.opt_rank.max()}",
                         f"{x.n_pairs.median():.0f}"])
    out += table(["pattern", "estimate", "gap / exact gap", "R^2 median (min)", "lowest-bin RMS error",
                  "argmin q optimal", "worst rank of the optimum under q", "pairs"], rows)
    rows = []
    for pattern in ("pipe", "lasso", "all"):
        a = base[(base.pattern == pattern) & (base.estimate == "K100")].set_index(["name", "seed"]).gap
        b = base[(base.pattern == pattern) & (base.estimate == "plain")].set_index(["name", "seed"]).gap
        r = (a / b.reindex(a.index)).groupby(level=0).median()
        rows.append([pattern, ratio_text(r)])
    out += ["Tail against plain, same SAMC chain (gap of q from the tail estimate / gap of q from the plain one):",
            ""] + table(["pattern", "ratio"], rows)
    t = s[s.tempered > 0]
    if len(t):
        a = t.set_index(["name", "seed", "estimate"]).ratio
        b = base[base.pattern == "all"].set_index(["name", "seed", "estimate"]).ratio.reindex(a.index)
        out += [f"Tempered weights (gamma = {t.tempered.iloc[0]:g}, all pairs, seed 0): gap ratio to the untempered "
                f"fit {ratio_text((a / b).values)}.", ""]
    return out


def anneal_lines() -> list[str]:
    a = rows_of("anneal.jsonl")
    if a is None:
        return []
    out = ["## Trotterized annealing (complete mixer, step 0.25)", "",
           "P_opt at the end of an anneal of total time T (median over instances):", ""]
    piv = a.pivot_table(index="arm", columns="T", values="p_opt", aggfunc="median")
    out += table(["arm"] + [f"T = {t:g}" for t in piv.columns],
                 [[arm] + [f"{v:.3f}" for v in row] for arm, row in piv.iterrows()])

    t_max = float(a["T"].max())
    th = a.groupby(["arm", "name"]).apply(t_half, include_groups=False).unstack(0)
    p_at = {T: a[a["T"] == T].pivot_table(index="name", columns="arm", values="p_opt") for T in (100, t_max)}
    final = a[a["T"] == t_max].set_index(["name", "arm"])
    rows = []
    for arm in th.columns:
        if arm == "std":
            continue
        r = th["std"] / th[arm]
        both = np.isfinite(th["std"]) & np.isfinite(th[arm])
        only_arm = np.isfinite(th[arm]) & ~np.isfinite(th["std"])
        only_std = np.isfinite(th["std"]) & ~np.isfinite(th[arm])
        bound = (t_max / th[arm][only_arm]).min() if only_arm.any() else np.nan
        fails = int((final.xs(arm, level="arm").p_opt < 0.1).sum())
        rows.append([arm, f"{np.isfinite(th[arm]).sum()}/{len(th)}", ratio_text(r[both]),
                     f"{only_arm.sum()}" + (f" (each > {bound:.1f})" if only_arm.any() else ""), f"{only_std.sum()}",
                     ratio_text((p_at[100][arm] / p_at[100]["std"]).values),
                     ratio_text((p_at[t_max][arm] / p_at[t_max]["std"]).values), fails])
    out += [f"T_0.5 is the time at which P_opt first reaches 0.5, interpolated linearly in log T between grid points "
            f"(infinite if P_opt < 0.5 at T = {t_max:g}). Speed-up T_std / T_arm over instances where both reach 0.5; "
            f"the next two columns count the instances where only one of them does (the speed-up there is censored: at "
            f"least T_max / T_arm). P_opt ratios to the standard cost are paired over instances. The last column counts "
            f"instances with P_opt < 0.1 at T = {t_max:g} (the anneal ends away from the optimum).", ""]
    out += table(["arm", "reaches 0.5", "T_std / T_arm (both reach)", "only the arm reaches", "only std reaches",
                  "P_opt / P_opt(std) at T = 100", f"at T = {t_max:g}", f"fails at T = {t_max:g}"], rows)
    n_reg = th.index.map(REGIMES).value_counts()
    rows = [[arm, f"{T:g}"] + by_regime(p_at[T][arm] / p_at[T]["std"]) for arm in th.columns if arm != "std"
            for T in (100, t_max)]
    out += [f"The same P_opt ratios by regime ({n_reg.get('binding', 0)} binding, {n_reg.get('slack', 0)} slack "
            "instances; the XY arms never leave F_k, so the regime changes only which instances are compared):", ""]
    out += table(["arm", "T", "binding", "slack"], rows)
    return out


def t_half(x: pd.DataFrame) -> float:
    """First crossing of P_opt = 0.5, linear in log T between grid points; inf if never reached."""
    x = x.sort_values("T")
    T, p = x["T"].to_numpy(float), x.p_opt.to_numpy(float)
    hit = np.flatnonzero(p >= 0.5)
    if not hit.size:
        return np.inf
    i = hit[0]
    if i == 0:
        return float(T[0])
    lo, hi = np.log(T[i - 1]), np.log(T[i])
    return float(np.exp(lo + (0.5 - p[i - 1]) / (p[i] - p[i - 1]) * (hi - lo)))


def train_lines() -> list[str]:
    d = rows_of("train.jsonl")
    if d is None:
        return []
    d = d[d.tag.fillna("") == ""]
    out = ["## Trained QAOA (complete mixer; budget of 800 evaluations of 1000 shots each, from the TQA scan)", ""]
    mean = d[d.loss == "mean"]
    if len(mean):
        piv = mean.pivot_table(index=["arm", "trainer"], columns="p", values="p_opt", aggfunc="median")
        out += ["Median P_opt (over instances and seeds), mean loss:", ""]
        out += table(["arm", "trainer"] + [f"p = {p}" for p in piv.columns],
                     [[a, t] + [f"{v:.3f}" for v in row] for (a, t), row in piv.iterrows()])
        per = mean.groupby(["name", "arm", "trainer", "p"]).p_opt.median().unstack("trainer")
        rows = []
        for other in ("sgld", "cobyla"):
            if other in per and "spsa" in per:
                for p in sorted(mean.p.unique()):
                    x = per.xs(p, level="p")
                    rows.append([f"{other} / spsa", p, ratio_text((x[other] / x["spsa"]).values)])
        out += ["Trainers, paired over (instance, arm), P_opt ratio:", ""] + table(["ratio", "p", "value"], rows)
        best = mean.groupby(["name", "arm", "p"]).p_opt.median().unstack("arm")
        rows = []
        for arm in [c for c in best.columns if c != "std" and "std" in best.columns]:
            for p in sorted(mean.p.unique()):
                x = best.xs(p, level="p")
                rows.append([f"{arm} / std", p, ratio_text((x[arm] / x["std"]).values)])
        out += ["Arms, paired over instances (all trainers pooled), P_opt ratio:", ""] + \
            table(["ratio", "p", "value"], rows)
        rows = []
        for arm in [c for c in best.columns if c != "std" and "std" in best.columns]:
            for p in sorted(mean.p.unique()):
                x = best.xs(p, level="p")
                rows.append([f"{arm} / std", p] + by_regime(x[arm] / x["std"]))
        out += ["The same by regime:", ""] + table(["ratio", "p", "binding", "slack"], rows)
        sg = mean[mean.trainer == "sgld"]
        if len(sg) and sg.eff_temp_last.notna().any():
            out += [f"SGLD temperature: T_t from {sg.temp_first.median():.2g} to {sg.temp_last.median():.2g}; "
                    f"effective temperature (T_t + eps_t Var(g_t)/2) from {sg.eff_temp_first.median():.2g} to "
                    f"{sg.eff_temp_last.median():.2g} (medians).", ""]
    cv = d[(d.trainer == "spsa") & d.arm.isin(["std", "logrank", "q-pipe"])]
    if cv.loss.nunique() > 1:
        per = cv.groupby(["name", "arm", "p", "loss"]).p_opt.median().unstack("loss")
        rows = []
        for ls in [c for c in per.columns if c != "mean"]:
            for arm in ("std", "logrank", "q-pipe"):
                x = per.xs(arm, level="arm")
                rows.append([arm, f"{ls} / mean", ratio_text((x[ls] / x["mean"]).values)])
        out += ["Mean against CVaR training (SPSA), P_opt ratio paired over (instance, p):", ""] + \
            table(["arm", "ratio", "value"], rows)
    return out


def penalty_lines() -> list[str]:
    d = rows_of("penalty.jsonl")
    if d is None:
        return []
    out = ["## The penalty arm on {0,1}^n (SPSA, transverse-field mixer)", ""]
    piv = d.pivot_table(index=["name", "rho_label"], columns=["loss", "p"], values="p_opt", aggfunc="median")
    out += ["Median P_opt over seeds:", ""]
    out += table(["instance", "regime", "rho"] + [f"{ls} p={p}" for ls, p in piv.columns],
                 [[n.replace("synthetic_wdn_", "syn_"), REGIMES[n], r] + [f"{v:.4f}" for v in row]
                  for (n, r), row in piv.iterrows()])
    best = d.groupby(["name", "loss", "p", "rho_label"]).p_opt.median().reset_index()
    best = best.loc[best.groupby(["name", "loss", "p"]).p_opt.idxmax()]
    out += ["Best rho per instance (median P_opt over seeds):", ""]
    out += table(["instance", "regime", "loss", "p", "best rho", "P_opt"],
                 [[r.name.replace("synthetic_wdn_", "syn_"), REGIMES[r.name], r.loss, r.p, r.rho_label,
                   f"{r.p_opt:.4f}"] for r in best.itertuples()])
    ff = d.pivot_table(index=["name", "rho_label"], columns="p", values="feasible_fraction", aggfunc="median")
    out += ["Median feasible fraction:", ""]
    out += table(["instance", "regime", "rho"] + [f"p={p}" for p in ff.columns],
                 [[n.replace("synthetic_wdn_", "syn_"), REGIMES[n], r] + [f"{v:.3f}" for v in row]
                  for (n, r), row in ff.iterrows()])
    t = rows_of("train.jsonl")
    if t is not None:
        t = t[(t.trainer == "spsa") & (t.tag.fillna("") == "")]
        best_pen = d.groupby(["name", "loss", "p", "rho_label"]).p_opt.median().groupby(["name", "loss", "p"]).max()
        rows = []
        for arm in ("std", "logrank"):
            xy = t[t.arm == arm].groupby(["name", "loss", "p"]).p_opt.median()
            j = pd.concat([xy.rename("xy"), best_pen.rename("pen")], axis=1, join="inner")
            for (ls, p), x in j.groupby(level=["loss", "p"]):
                r = (x.xy / x.pen).droplevel(["loss", "p"])
                rows.append([arm, ls, p] + by_regime(r))
        out += ["XY arm against the penalty arm at its best rho (chosen per instance with knowledge of the optimum), "
                "P_opt ratio, by regime. On slack instances rho = 0 is exact and the penalty circuit is unconstrained "
                "QAOA on C:", ""] + table(["XY arm", "loss", "p", "XY / penalty, binding", "slack"], rows)
    return out


def main() -> None:
    lines = ["# E3: QAOA with the multicanonical cost, its surrogates and the baselines", ""]
    for part in (surrogate_lines, anneal_lines, train_lines, penalty_lines):
        lines += part()
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
