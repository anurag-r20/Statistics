"""SAMC estimate of the density of states on F_k (proposal Section 2.4).

The update rule is the course module's (``SAMC.samc``) with the uniform target psi = 1 on F_k: Metropolis-Hastings
on the working density p_theta(x) proportional to exp(-theta_{J(x)}), then

    theta <- theta + gamma_t (e_J - pi),    gamma_t = (t0 / max(t0, t))^eta,

with J the subregion of the new state. The subregions follow ``SAMC.energy_regions``: for increasing levels
u_1 < ... < u_{m-1}, E_1 = {C <= u_1}, E_i = {u_{i-1} < C <= u_i}, E_m = {C > u_{m-1}}. Under the conditions of
Liang, Liu & Carroll (2007), theta_i - log pi_i -> log g_i + const on the visited subregions; the constant is fixed
by sum_i g_i = binom(n, k).

The proposal is a swap: remove a uniformly chosen sensor and add one at a uniformly chosen empty junction. It is
symmetric (probability 1 / (k (n - k)) both ways) and changes C through the two junctions and their pipes only,
so a step costs O(k + degree) with the incremental cost difference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import comb, log

import numba as nb
import numpy as np
from scipy.special import logsumexp

from mcqaoa.instances import QKPInstance, cost

RECOMPUTE_EVERY = 100_000  # exact recomputation of C, so rounding in the running cost cannot drift


@dataclass(frozen=True)
class SAMCResult:
    levels: np.ndarray          # u_1 < ... < u_{m-1}
    theta: np.ndarray           # final log weights, one per subregion
    desired: np.ndarray         # pi
    visited: np.ndarray         # whether each subregion was ever visited
    counts: np.ndarray          # visits per subregion after burn-in
    best_cost: float
    worst_cost: float           # highest cost of any state visited
    best_state: np.ndarray      # occupied junctions of the lowest-cost state, sorted
    acceptance_rate: float
    n_iters: int
    log_size: float             # log binom(n, k)
    samples: np.ndarray         # stored states (occupied junctions), shape (n_stored, k)
    sample_costs: np.ndarray
    sample_regions: np.ndarray
    census_states: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.int64))  # distinct states
    census_costs: np.ndarray = field(default_factory=lambda: np.empty(0))  # at or below census_level, and costs
    census_complete: bool = True  # False if the census buffer filled up, so some states may be missing

    @property
    def log_g(self) -> np.ndarray:
        """log g_i, normalized so sum_i g_i = binom(n, k) over visited subregions; -inf elsewhere."""
        raw = np.where(self.visited, self.theta + np.log(self.desired), -np.inf)
        return raw - logsumexp(raw) + self.log_size

    @property
    def flatness(self) -> float:
        """min over visited subregions of counts / (expected counts under pi): 1 is perfectly flat."""
        c = self.counts[self.visited].astype(float)
        p = self.desired[self.visited] / self.desired[self.visited].sum()
        return float(np.min(c / (c.sum() * p))) if c.sum() > 0 else 0.0


def uniform_levels(e_low: float, e_high: float, n_regions: int) -> np.ndarray:
    """Levels splitting [e_low, e_high] into n_regions equal subregions (the outer two are open-ended)."""
    if n_regions < 2 or not e_low < e_high:
        raise ValueError("need n_regions >= 2 and e_low < e_high")
    return np.linspace(e_low, e_high, n_regions + 1)[1:-1]


@nb.njit(cache=True)
def _cost(occ, linear, indptr, indices, wts, constant):
    s = constant
    for i in range(occ.shape[0]):
        if occ[i]:
            s += linear[i]
            for p in range(indptr[i], indptr[i + 1]):
                j = indices[p]
                if j > i and occ[j]:
                    s += wts[p]
    return s


@nb.njit(cache=True)
def _swap_delta(occ, i, j, linear, indptr, indices, wts):
    """C(x - e_i + e_j) - C(x) for occupied i and empty j."""
    d = -linear[i] + linear[j]
    for p in range(indptr[i], indptr[i + 1]):
        if occ[indices[p]]:
            d -= wts[p]
    occ[i] = False
    for p in range(indptr[j], indptr[j + 1]):
        if occ[indices[p]]:
            d += wts[p]
    occ[i] = True
    return d


@nb.njit(cache=True)
def _samc_kernel(linear, indptr, indices, wts, constant, occ0, levels, pi, n_iters, t0, eta, burn_in, thin, seed,
                 recompute_every, e_floor, census_level, census_cap):
    np.random.seed(seed)
    n = occ0.shape[0]
    occ = occ0.copy()
    k = 0
    for i in range(n):
        if occ[i]:
            k += 1
    inside = np.empty(k, dtype=np.int64)
    outside = np.empty(n - k, dtype=np.int64)
    a = 0
    b = 0
    for i in range(n):
        if occ[i]:
            inside[a] = i
            a += 1
        else:
            outside[b] = i
            b += 1
    m = levels.shape[0] + 1
    theta = np.zeros(m)
    visited = np.zeros(m, dtype=np.bool_)
    counts = np.zeros(m, dtype=np.int64)
    E = _cost(occ, linear, indptr, indices, wts, constant)
    J = np.searchsorted(levels, E, side="left")
    visited[J] = True
    best_E = E
    worst_E = E
    best = inside.copy()
    n_store = max(0, (n_iters - burn_in) // thin) if thin > 0 else 0
    samples = np.empty((n_store, k), dtype=np.int64)
    s_costs = np.empty(n_store)
    s_regions = np.empty(n_store, dtype=np.int64)
    stored = 0
    accepted = 0
    # census: every state at or below census_level the chain enters (with repeats; deduplicated by the caller).
    # Recording draws no random numbers, so it leaves the chain unchanged.
    c_states = np.empty((census_cap, k), dtype=np.int64)
    c_costs = np.empty(census_cap)
    n_census = 0
    overflow = False
    if E <= census_level:
        if n_census < census_cap:
            c_states[n_census] = np.sort(inside)
            c_costs[n_census] = E
            n_census += 1
        else:
            overflow = True
    for t in range(1, n_iters + 1):
        if k > 0 and k < n:
            a = np.random.randint(0, k)
            b = np.random.randint(0, n - k)
            i = inside[a]
            j = outside[b]
            E_new = E + _swap_delta(occ, i, j, linear, indptr, indices, wts)
            J_new = np.searchsorted(levels, E_new, side="left")
            # a proposal below the floor is rejected before the random draw, so e_floor = -inf keeps the stream
            if E_new >= e_floor and np.random.random() < np.exp(min(0.0, theta[J] - theta[J_new])):
                occ[i] = False
                occ[j] = True
                inside[a] = j
                outside[b] = i
                E = E_new
                J = J_new
                accepted += 1
                if E < best_E:
                    best_E = E
                    best = inside.copy()
                if E > worst_E:
                    worst_E = E
                if E <= census_level:
                    if n_census < census_cap:
                        c_states[n_census] = np.sort(inside)
                        c_costs[n_census] = E
                        n_census += 1
                    else:
                        overflow = True
        if recompute_every > 0 and t % recompute_every == 0:
            E = _cost(occ, linear, indptr, indices, wts, constant)
            J = np.searchsorted(levels, E, side="left")
        gamma = (t0 / max(t0, float(t))) ** eta
        for r in range(m):
            theta[r] -= gamma * pi[r]
        theta[J] += gamma
        visited[J] = True
        if t > burn_in:
            counts[J] += 1
            if thin > 0 and (t - burn_in) % thin == 0 and stored < n_store:
                samples[stored] = np.sort(inside)
                s_costs[stored] = E
                s_regions[stored] = J
                stored += 1
    return (theta, visited, counts, best_E, worst_E, np.sort(best), accepted, samples, s_costs, s_regions,
            c_states[:n_census], c_costs[:n_census], overflow)


def samc_feasible(
    instance: QKPInstance,
    levels,
    n_iters: int,
    t0: float = 1000.0,
    eta: float = 1.0,
    desired=None,
    burn_in: int = 0,
    thin: int = 0,
    seed: int = 0,
    x0=None,
    e_floor: float = -np.inf,
    census_level: float = -np.inf,
    census_cap: int = 1_000_000,
) -> SAMCResult:
    """Run SAMC with swap moves on F_k for the given cost levels.

    ``thin`` > 0 stores every thin-th state after burn-in (for the surrogate fit); ``x0`` is a list of k occupied
    junctions (default: a uniformly random placement drawn with ``seed``, redrawn until its cost is at least
    ``e_floor``). With a finite ``e_floor`` every proposal below it is rejected, so the sampler never sees the
    states there: the truncation experiment of E2. The normalization still uses binom(n, k).

    With a finite ``census_level``, the distinct states the chain visits at cost <= census_level are returned with
    their exact costs (up to ``census_cap`` visits); it draws no random numbers, so the chain is unchanged.
    """
    levels = np.asarray(levels, dtype=float)
    if levels.ndim != 1 or levels.size == 0 or np.any(np.diff(levels) <= 0):
        raise ValueError("levels must be a non-empty, strictly increasing sequence")
    if n_iters < 1 or burn_in < 0 or thin < 0:
        raise ValueError("need n_iters >= 1, burn_in >= 0 and thin >= 0")
    if t0 <= 0 or not 0.5 < eta <= 1:
        raise ValueError("need t0 > 0 and 0.5 < eta <= 1")
    if census_cap < 0:
        raise ValueError("census_cap must be nonnegative")
    m = levels.size + 1
    pi = np.full(m, 1.0 / m) if desired is None else np.asarray(desired, dtype=float)
    if pi.shape != (m,) or np.any(pi <= 0):
        raise ValueError("desired must have one positive entry per subregion")
    pi = pi / pi.sum()
    rng = np.random.default_rng(seed)
    start = rng.choice(instance.n, size=instance.k, replace=False) if x0 is None else np.asarray(x0, dtype=np.int64)
    if x0 is None and np.isfinite(e_floor):
        for _ in range(10_000):
            x = np.zeros(instance.n, dtype=np.int8)
            x[start] = 1
            if cost(instance, x) >= e_floor:
                break
            start = rng.choice(instance.n, size=instance.k, replace=False)
        else:
            raise ValueError("no random placement above e_floor in 10000 draws")
    if len(start) != instance.k or len(set(start.tolist())) != instance.k or start.min(initial=0) < 0 or \
            start.max(initial=-1) >= instance.n:
        raise ValueError(f"x0 must list {instance.k} distinct junctions in range({instance.n})")
    occ0 = np.zeros(instance.n, dtype=np.bool_)
    occ0[start] = True
    indptr, indices, wts = instance.adjacency()
    out = _samc_kernel(instance.linear, indptr, indices, wts, instance.constant, occ0, levels, pi, int(n_iters),
                       float(t0), float(eta), int(burn_in), int(thin), int(rng.integers(2**31 - 1)), RECOMPUTE_EVERY,
                       float(e_floor), float(census_level), int(census_cap) if np.isfinite(census_level) else 0)
    theta, visited, counts, best_E, worst_E, best, accepted, samples, s_costs, s_regions, c_states, c_costs, \
        overflow = out
    if c_costs.size:
        c_states, first = np.unique(c_states, axis=0, return_index=True)
        c_costs = c_costs[first]
    return SAMCResult(levels=levels, theta=theta, desired=pi, visited=visited, counts=counts, best_cost=float(best_E),
                      worst_cost=float(worst_E), best_state=best, acceptance_rate=accepted / n_iters, n_iters=int(n_iters),
                      log_size=log(comb(instance.n, instance.k)), samples=samples, sample_costs=s_costs,
                      sample_regions=s_regions, census_states=c_states, census_costs=c_costs,
                      census_complete=not overflow)


def exact_log_g(costs, levels) -> np.ndarray:
    """log g_i from enumerated costs, binned like SAMC (-inf for empty subregions): the oracle for checks."""
    levels = np.asarray(levels, dtype=float)
    J = np.searchsorted(levels, np.asarray(costs, dtype=float), side="left")
    counts = np.bincount(J, minlength=levels.size + 1).astype(float)
    with np.errstate(divide="ignore"):
        return np.log(counts)
