"""Holm-adjusted p-values for the paired comparisons the paper reports (Results/holm.md).

    .venv/bin/python Project/Scripts/holm.py

Each experiment is one family: every Wilcoxon signed-rank test behind a comparison in E2's or E3's tables and text.
The raw p-values are read from the summaries (Results/e2/summary.md, Results/e3/summary.md), which compute them on
the log ratios paired over instances; Holm's step-down procedure then controls the family-wise error rate in each
family. E4 compares arms by shot-bootstrap intervals instead (summarize_e4.py), with six or four instances per
regime, too few for a useful signed-rank test.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "Results"
P = re.compile(r"p = ([0-9.]+(?:e[-+]?[0-9]+)?)")


def table_after(text: str, marker: str, header: bool = True) -> list[list[str]]:
    """Rows (cells) of the first markdown table after the first line that starts with marker (which may be the
    table's own header line: then pass header=False)."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(marker))
    rows, seen = [], False
    for line in lines[start + 1:]:
        if line.startswith("|"):
            seen = True
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not set("".join(cells)) <= set("-"):
                rows.append(cells)
        elif seen:
            break
    return rows[1:] if header else rows


def pick(rows, keys: tuple[str, ...], col: int) -> float:
    for cells in rows:
        if tuple(cells[:len(keys)]) == keys:
            m = P.search(cells[col])
            if m:
                return float(m.group(1))
    raise KeyError(keys)


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def e2_family() -> list[tuple[str, float]]:
    text = (RESULTS / "e2" / "summary.md").read_text()
    out = []
    for mixer in ("complete", "pipe"):
        rows = table_after(text, f"## Gate comparisons, {mixer} mixer")
        for label in ("exact a=1 / standard", "exact a=1 / best control",
                      "samc7 a=1 / exact a=1 (binning + Monte Carlo)", "samc7 a=1 / best control",
                      "samc7-tailK100 a=1 / exact a=1", "samc7-tailK100 a=1 / best control",
                      "trunc-linear d=10 / exact a=1", "trunc-linear d=100 / exact a=1",
                      "trunc-linear d=1000 / exact a=1", "trunc-linear d=1000 / standard"):
            out.append((f"{mixer}: {label}", pick(rows, (label,), 1)))
        rows = table_after(text, f"Interior minimum (smallest strict local minimum of the 41-point profile; "
                                 f"instances where both variants have one) and final gap f_(2) - f_(1), {mixer} mixer")
        out.append((f"{mixer}: final gap, samc7 / exact", pick(rows, ("samc7 a=1 / exact a=1 (binning + Monte Carlo)",), 2)))
    return out


def e3_family() -> list[tuple[str, float]]:
    text = (RESULTS / "e3" / "summary.md").read_text()
    out = []
    rows = table_after(text, "| pattern | estimate | gap / exact gap", header=False)
    for pattern in ("pipe", "lasso", "all"):
        for est in ("plain", "K100"):
            out.append((f"surrogate {pattern} {est} / exact gap", pick(rows, (pattern, est), 2)))
    rows = table_after(text, "Tail against plain")
    for pattern in ("pipe", "lasso", "all"):
        out.append((f"surrogate {pattern}, tail / plain", pick(rows, (pattern,), 1)))
    rows = table_after(text, "T_0.5 is the time")
    for arm in ("logrank", "sqrt", "q-all", "q-pipe", "q-lasso"):
        out.append((f"anneal {arm} / std, T = 100", pick(rows, (arm,), 5)))
        out.append((f"anneal {arm} / std, T = 1000", pick(rows, (arm,), 6)))
    rows = table_after(text, "Trainers, paired over")
    for ratio in ("sgld / spsa", "cobyla / spsa"):
        for p in ("1", "2", "4", "8"):
            out.append((f"{ratio}, p = {p}", pick(rows, (ratio, p), 2)))
    rows = table_after(text, "Arms, paired over instances")
    for arm in ("logrank", "q-all", "q-pipe", "sqrt"):
        for p in ("1", "2", "4", "8"):
            out.append((f"trained {arm} / std, p = {p}", pick(rows, (f"{arm} / std", p), 2)))
    rows = table_after(text, "Mean against CVaR")
    for arm in ("std", "logrank", "q-pipe"):
        for eta in ("0.1", "0.25"):
            out.append((f"{arm}, cvar{eta} / mean", pick(rows, (arm, f"cvar{eta} / mean"), 2)))
    return out


def main() -> None:
    lines = ["# Holm-adjusted p-values (one family per experiment)", "",
             "Raw p: Wilcoxon signed-rank test on log ratios paired over instances, from the experiment's summary. "
             "Holm: step-down adjustment within the family.", ""]
    for name, fam in (("E2", e2_family()), ("E3", e3_family())):
        p = np.array([v for _, v in fam])
        adj = holm(p)
        lines += [f"## {name} ({len(fam)} comparisons; {int(np.sum(adj < 0.05))} below 0.05 after adjustment)", "",
                  "| comparison | raw p | Holm p |", "|---|---|---|"]
        lines += [f"| {label} | {raw:.2g} | {a:.2g} |" for (label, raw), a in zip(fam, adj)] + [""]
    (RESULTS / "holm.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
