"""Estimated densities of states for E2: exact counts in bins, two-stage SAMC, and the truncation experiment.

Proposal Sections 2.4 and 2.6 and experiment E2. Three estimates of log G feed the same transform:

* exact per-state counts (``transforms.multicanonical``), the pilot's estimate, where the optimum has G = 1 and
  the second-best state G = 2;
* exact counts in SAMC-style bins (``exact_binned``), which has the binning bias but no Monte Carlo error;
* SAMC (``samc_two_stage``), which has both.

A binned estimate gives log G exactly at the bin edges and linearly in between, anchored at G = 1 at the lowest
cost seen (``transforms.log_cumulative_interpolator``), so it removes the jump from G = 1 to G = 2 at the bottom
of the spectrum. The truncation experiment hides every state below a cutoff E_c (the best ``hidden`` states) and
fills log G in below E_c with the flat or the linear rule.

An exact tail restores the jump: SAMC sees individual states, so it can keep a census of the distinct states it
visits in the lowest bin, with their exact costs. Below the top of that bin, log G is then the exact per-state
log #{C <= E} over the census; above, the binned interpolation resumes from the census count. With the full
lowest bin (``exact_binned(..., tail=True)``) this is the oracle limit of the census.

SAMC is not given the optimum or the cost range. Stage 1 runs a tenth of the budget on bins spanning bounds that
need no solver (``cost_bounds``); stage 2 runs the full budget on bins spanning the lowest and highest costs that
stage 1 saw, starting from the best state it found. Both stages count toward the SAMC cost.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import comb

import numpy as np

from mcqaoa.instances import QKPInstance, cost
from mcqaoa.samc import exact_log_g, samc_feasible, uniform_levels
from mcqaoa.transforms import f_alpha, log_cumulative_interpolator, scale_to_unit

N_REGIONS = 100
STAGE1_FRACTION = 0.1


@dataclass(frozen=True)
class BinnedDOS:
    """A binned density of states: log g per subregion of ``levels``, and the lowest and highest costs seen."""

    levels: np.ndarray
    log_g: np.ndarray
    e_low: float
    e_high: float
    source: str                  # "exact" or "samc"
    steps: int = 0               # SAMC steps, both stages
    flatness: float = float("nan")
    acceptance_rate: float = float("nan")
    tail_costs: np.ndarray | None = None  # exact costs of the distinct states known at or below tail_level
    tail_level: float = float("nan")

    def bin_top(self, bins: int = 1) -> float:
        """Upper edge of the ``bins``-th subregion counted from the one that holds e_low (1: the lowest bin)."""
        j = int(np.searchsorted(self.levels, self.e_low, side="left")) + bins - 1
        return float(min(self.levels[j], self.e_high)) if j < self.levels.size else float(self.e_high)

    def log_G(self, below: str = "flat"):
        base = log_cumulative_interpolator(self.levels, self.log_g, self.e_low, self.e_high, below=below)
        if self.tail_costs is None or len(self.tail_costs) == 0:
            return base
        tail = np.sort(np.asarray(self.tail_costs, dtype=float))
        top = self.tail_level
        above = self.levels[self.levels > top]
        nxt = float(min(above[0], self.e_high)) if above.size and above[0] < self.e_high else float(self.e_high)
        l_top = float(np.log(tail.size))
        l_next = max(float(base(nxt)), l_top)
        tol = 1e-9 * (self.e_high - self.e_low)  # census costs are recomputed, so allow rounding in ties

        def log_G(E) -> np.ndarray:
            E = np.asarray(E, dtype=float)
            rank = np.searchsorted(tail, E + tol, side="right")
            out = np.where(E <= top + tol, np.log(np.maximum(rank, 1)), base(E))
            if nxt > top:
                mid = (E > top + tol) & (E < nxt)
                out = np.where(mid, l_top + (E - top) * (l_next - l_top) / (nxt - top), out)
            return out

        return log_G

    def log_rank(self, costs, below: str = "flat") -> np.ndarray:
        """v-hat: the interpolated log G of each cost, scaled to [0, 1] over the given states."""
        return scale_to_unit(self.log_G(below)(np.asarray(costs, dtype=float)))

    def transform(self, costs, alpha: float = 1.0, below: str = "flat") -> np.ndarray:
        """f_alpha computed from this estimate (cost in [0, 1] on the given states)."""
        return f_alpha(self.log_rank(costs, below), alpha)


def cost_bounds(instance: QKPInstance) -> tuple[float, float]:
    """Bounds on C over F_k that need no solver.

    C = sum_i c_i x_i + sum w_ij (1 - x_i)(1 - x_j) with w >= 0: the pipe term lies in [0, sum w], and the linear
    term lies between the sums of the k smallest and the k largest c_i.
    """
    c = np.sort(instance.c)
    k = instance.k
    low = float(c[:k].sum())
    high = float(c[len(c) - k:].sum() + np.sum(instance.weights)) if k else float(np.sum(instance.weights))
    return low, high


def cutoff(costs, hidden: int) -> float:
    """E_c for the truncation experiment: the (hidden + 1)-th lowest cost, so the best ``hidden`` states lie below
    it (fewer if the cost at E_c is tied)."""
    costs = np.sort(np.asarray(costs, dtype=float))
    if not 0 <= hidden < costs.size:
        raise ValueError(f"hidden must be in [0, {costs.size}), got {hidden}")
    return float(costs[hidden])


def exact_binned(costs, n_regions: int = N_REGIONS, e_floor: float = -np.inf, levels=None,
                 tail_bins: int = 0) -> BinnedDOS:
    """Exact counts of the states at or above ``e_floor`` in ``n_regions`` equal bins over their cost range (or in
    the given ``levels``): the limit of SAMC with the same bins and floor. With ``tail_bins`` > 0, every state of
    the lowest ``tail_bins`` bins is known exactly (the limit of a complete census)."""
    costs = np.asarray(costs, dtype=float)
    visible = costs[costs >= e_floor]
    lo, hi = float(visible.min()), float(visible.max())
    levels = uniform_levels(lo, hi, n_regions) if levels is None else np.asarray(levels, dtype=float)
    dos = BinnedDOS(levels=levels, log_g=exact_log_g(visible, levels), e_low=lo, e_high=hi, source="exact")
    if tail_bins > 0:
        top = dos.bin_top(tail_bins)
        dos = replace(dos, tail_costs=visible[visible <= top], tail_level=top)
    return dos


def samc_two_stage(instance: QKPInstance, budget: int, seed: int, n_regions: int = N_REGIONS,
                   e_floor: float = -np.inf, stage1_fraction: float = STAGE1_FRACTION,
                   t0: float = 1000.0, census_bins: int = 0) -> BinnedDOS:
    """SAMC estimate of the binned density of states with no knowledge of the optimum or the cost range.

    With ``census_bins`` > 0, stage 2 also records the distinct states it visits in its lowest ``census_bins``
    bins, and their exact costs become ``tail_costs``. The chain is the same either way."""
    if budget < 10 or not 0 < stage1_fraction <= 1:
        raise ValueError("need budget >= 10 and 0 < stage1_fraction <= 1")
    if comb(instance.n, instance.k) < 2:
        raise ValueError("a density of states needs at least two placements")
    low, high = cost_bounds(instance)
    low = max(low, e_floor) if np.isfinite(e_floor) else low
    n1 = max(1, int(stage1_fraction * budget))
    r1 = samc_feasible(instance, uniform_levels(low, high, n_regions), n1, t0=t0, seed=2 * seed, e_floor=e_floor)
    lo, hi = r1.best_cost, r1.worst_cost
    if not lo < hi:  # stage 1 saw a single cost; widen to the bounds
        lo, hi = low, high
    levels2 = uniform_levels(lo, hi, n_regions)
    census_level = float(levels2[min(census_bins, levels2.size) - 1]) if census_bins > 0 else -np.inf
    r2 = samc_feasible(instance, levels2, int(budget), t0=t0, seed=2 * seed + 1, x0=r1.best_state,
                       e_floor=e_floor, census_level=census_level)
    tail = None
    if census_bins > 0:
        x = np.zeros((len(r2.census_states), instance.n), dtype=np.int8)
        for row, occupied in zip(x, r2.census_states):
            row[occupied] = 1
        tail = np.array([cost(instance, row) for row in x])
    return BinnedDOS(levels=r2.levels, log_g=r2.log_g, e_low=min(r1.best_cost, r2.best_cost),
                     e_high=max(r1.worst_cost, r2.worst_cost), source="samc", steps=n1 + int(budget),
                     flatness=r2.flatness, acceptance_rate=r2.acceptance_rate, tail_costs=tail,
                     tail_level=census_level)
