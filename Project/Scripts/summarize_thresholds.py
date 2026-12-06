"""Summary of the penalty thresholds (Results/thresholds/thresholds.csv) by instance kind and regime.

    .venv/bin/python Project/Scripts/summarize_thresholds.py      # writes Results/thresholds/summary.md
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "Results" / "thresholds"


def summarize(d: pd.DataFrame) -> str:
    lines = ["# Penalty thresholds: summary", "",
             f"{len(d)} instances; every Gurobi solve optimal: {bool(d.all_optimal.all())} "
             f"(largest MIP gap {d.max_gap.max():.1e}); rho* <= rho_det on every instance: "
             f"{bool((d.rho_star <= d.rho_det + 1e-12).all())}.", ""]
    e = d[d.enum_rho_star.notna()]
    if len(e):
        lines += [f"Enumeration check on {len(e)} instances with n <= 22: largest difference "
                  f"{(e.rho_star - e.enum_rho_star).abs().max():.1e} in rho* and "
                  f"{(e.kappa - e.enum_kappa).abs().max():.1e} in kappa.", ""]
    lines += ["| Kind | Regime | Instances | median rho* | median rho_det / rho* | median kappa | min kappa |",
              "|---|---|---|---|---|---|---|"]
    for (kind, regime), g in d.groupby(["kind", "regime"]):
        ratio = f"{g.rho_det_over_rho_star.median():.1f}" if regime == "binding" else "-"
        rho = f"{g.rho_star.median():.3g}" if regime == "binding" else "-"
        lines.append(f"| {kind} | {regime} | {len(g)} | {rho} | {ratio} | {g.kappa.median():.3g} | "
                     f"{g.kappa.min():.3g} |")
    b = d[d.regime == "binding"]
    sv = b[b.n <= 24]
    lines += ["", f"Binding instances where m* = k + 1 (one sensor too many is the cheapest violation): "
                  f"{int((b.m_star == b.k + 1).sum())} of {len(b)}.",
              f"Binding instances in the penalty arm's SV range (n <= 24): {len(sv)}, kappa(rho*) median "
              f"{sv.kappa.median():.3f} (range {sv.kappa.min():.3f} to {sv.kappa.max():.3f}).", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    d = pd.read_csv(RESULTS / "thresholds.csv")
    d["rho_det_over_rho_star"] = pd.to_numeric(d.rho_det_over_rho_star, errors="coerce")
    d["enum_rho_star"] = pd.to_numeric(d.enum_rho_star, errors="coerce")
    d["enum_kappa"] = pd.to_numeric(d.enum_kappa, errors="coerce")
    text = summarize(d)
    (RESULTS / "summary.md").write_text(text)
    print(text)
