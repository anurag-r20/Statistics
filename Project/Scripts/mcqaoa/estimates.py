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

An exact tail restores the jump: SAMC sees individual states, so it can keep the distinct low-cost states it
visits, with their exact costs. Below the top of the tail, log G is the exact per-state log #{C <= E} over those
states; above, it rises linearly from log (tail size) to the next bin edge, and the binned interpolation resumes.
Two tails:

* the tail archive (``tail_states`` = K): the K lowest-cost distinct states stage 2 visits. Its top is the lowest
  cost the archive dropped, so it is scale-free (K states whatever the bin widths) and bounded in memory. This is
  the estimator for E3 on.
* the census (``census_bins`` = b): every state visited in the lowest b bins, the E2 gate's first version. Its
  size follows the bin occupancy, which grows with the instance.

``exact_binned(..., tail_states=K)`` and ``exact_binned(..., tail_bins=b)`` are their oracle limits, the chain
having visited every state in the tail.

SAMC is not given the optimum or the cost range. Stage 1 runs a tenth of the budget on bins spanning bounds that
need no solver (``cost_bounds``); stage 2 runs the full budget on bins spanning the lowest and highest costs that
stage 1 saw, starting from the best state it found. Both stages count toward the SAMC cost.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import comb

import numpy as np

from mcqaoa.instances import QKPInstance
from mcqaoa.samc import exact_log_g, samc_feasible, uniform_levels
from mcqaoa.transforms import f_alpha, log_cumulative_interpolator, scale_to_unit

N_REGIONS = 100
STAGE1_FRACTION = 0.1
CENSUS_CAP = 100_000  # distinct states a census keeps before it drops the highest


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
    tail_counts: np.ndarray | None = None  # SAMC: times the chain entered each tail state (a completeness check)
    samples: np.ndarray | None = None      # SAMC with thin > 0: stage-2 states (occupied junctions), shape (N, k)
    sample_costs: np.ndarray | None = None
    sample_regions: np.ndarray | None = None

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


def archive_tail(costs, cutoff: float, level: float, tol: float) -> tuple[np.ndarray, float]:
    """The exact tail an archive supports: (its costs, its top).

    The archive holds every visited state with cost below ``cutoff`` (the lowest cost it dropped) and at or below
    ``level``. States within ``tol`` of the cutoff are left out, since a tie there may be only partly archived. The
    top is min(level, just below the cutoff); with neither finite (nothing dropped, no level) it is the highest
    archived cost."""
    c = np.sort(np.asarray(costs, dtype=float))
    c = c[(c < cutoff - tol) & (c <= level + tol)]
    top = min(level, cutoff - 2 * tol)  # the cutoff state itself falls outside log_G's exact region (top + tol)
    if not np.isfinite(top):
        top = float(c[-1]) if c.size else -np.inf
    return c, float(top)


def cutoff(costs, hidden: int) -> float:
    """E_c for the truncation experiment: the (hidden + 1)-th lowest cost, so the best ``hidden`` states lie below
    it (fewer if the cost at E_c is tied)."""
    costs = np.sort(np.asarray(costs, dtype=float))
    if not 0 <= hidden < costs.size:
        raise ValueError(f"hidden must be in [0, {costs.size}), got {hidden}")
    return float(costs[hidden])


def exact_binned(costs, n_regions: int = N_REGIONS, e_floor: float = -np.inf, levels=None,
                 tail_bins: int = 0, tail_states: int = 0) -> BinnedDOS:
    """Exact counts of the states at or above ``e_floor`` in ``n_regions`` equal bins over their cost range (or in
    the given ``levels``): the limit of SAMC with the same bins and floor. With ``tail_bins`` > 0, every state of
    the lowest ``tail_bins`` bins is known exactly (the limit of a complete census); with ``tail_states`` = K > 0,
    the K lowest states are (the limit of the tail archive)."""
    if tail_bins and tail_states:
        raise ValueError("give tail_bins or tail_states, not both")
    if tail_bins < 0 or tail_states < 0:
        raise ValueError("tail_bins and tail_states must be nonnegative")
    costs = np.asarray(costs, dtype=float)
    visible = costs[costs >= e_floor]
    lo, hi = float(visible.min()), float(visible.max())
    levels = uniform_levels(lo, hi, n_regions) if levels is None else np.asarray(levels, dtype=float)
    dos = BinnedDOS(levels=levels, log_g=exact_log_g(visible, levels), e_low=lo, e_high=hi, source="exact")
    if tail_bins > 0:
        top = dos.bin_top(tail_bins)
        dos = replace(dos, tail_costs=visible[visible <= top], tail_level=top)
    if tail_states > 0:
        ordered = np.sort(visible)
        cut = float(ordered[tail_states]) if tail_states < ordered.size else np.inf
        tail, top = archive_tail(ordered[:tail_states], cut, np.inf, 1e-9 * (hi - lo))
        dos = replace(dos, tail_costs=tail, tail_level=top)
    return dos


def samc_two_stage(instance: QKPInstance, budget: int, seed: int, n_regions: int = N_REGIONS,
                   e_floor: float = -np.inf, stage1_fraction: float = STAGE1_FRACTION,
                   t0: float = 1000.0, census_bins: int = 0, tail_states: int = 0,
                   census_cap: int = CENSUS_CAP, thin: int = 0) -> BinnedDOS:
    """SAMC estimate of the binned density of states with no knowledge of the optimum or the cost range.

    With ``tail_states`` = K > 0, stage 2 keeps the tail archive, the K lowest-cost distinct states it visits, and
    their exact costs become ``tail_costs``. With ``census_bins`` = b > 0, it keeps every distinct state it visits
    in its lowest b bins instead (at most ``census_cap``; past that, the tail ends below the lowest dropped state).
    The chain is the same either way. With ``thin`` > 0, every thin-th stage-2 state is kept in ``samples`` (for
    the surrogate fit of Section 2.5); storing them draws no random numbers either."""
    if budget < 10 or not 0 < stage1_fraction <= 1:
        raise ValueError("need budget >= 10 and 0 < stage1_fraction <= 1")
    if census_bins and tail_states:
        raise ValueError("give census_bins or tail_states, not both")
    if census_bins < 0 or tail_states < 0:
        raise ValueError("census_bins and tail_states must be nonnegative")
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
    level = float(levels2[min(census_bins, levels2.size) - 1]) if census_bins > 0 else np.inf
    size = census_cap if census_bins > 0 else tail_states
    r2 = samc_feasible(instance, levels2, int(budget), t0=t0, seed=2 * seed + 1, x0=r1.best_state,
                       e_floor=e_floor, archive_size=size, archive_level=level, thin=thin)
    e_low, e_high = min(r1.best_cost, r2.best_cost), max(r1.worst_cost, r2.worst_cost)
    dos = BinnedDOS(levels=r2.levels, log_g=r2.log_g, e_low=e_low, e_high=e_high, source="samc",
                    steps=n1 + int(budget), flatness=r2.flatness, acceptance_rate=r2.acceptance_rate)
    if thin > 0:
        dos = replace(dos, samples=r2.samples, sample_costs=r2.sample_costs, sample_regions=r2.sample_regions)
    if size == 0:
        return dos
    tail, top = archive_tail(r2.archive_costs, r2.archive_cutoff, level, 1e-9 * (e_high - e_low))
    counts = r2.archive_counts[:tail.size]  # both sorted by cost, and archive_tail keeps a prefix
    return replace(dos, tail_costs=tail, tail_level=top, tail_counts=counts)
