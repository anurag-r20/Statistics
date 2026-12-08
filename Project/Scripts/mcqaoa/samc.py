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
ZOBRIST_SEED = 0x5A3C  # seed of the archive's hash keys (any fixed value)
ARCHIVE_TOL = 1e-11     # archive costs this close (relative to the level range) count as tied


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
    # the archive: the lowest-cost distinct states the chain visited at or below archive_level (at most
    # archive_size of them), sorted by cost, with their costs and the number of times the chain entered each
    archive_states: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.int64))
    archive_costs: np.ndarray = field(default_factory=lambda: np.empty(0))
    archive_counts: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    archive_cutoff: float = float("inf")  # lowest cost of a visited state the archive dropped (inf: none dropped)

    @property
    def log_g(self) -> np.ndarray:
        """log g_i, normalized so sum_i g_i = binom(n, k) over visited subregions; -inf elsewhere."""
        raw = np.where(self.visited, self.theta + np.log(self.desired), -np.inf)
        return raw - logsumexp(raw) + self.log_size

    @property
    def archive_complete(self) -> bool:
        """True if the archive dropped no visited state at or below archive_level."""
        return bool(np.isinf(self.archive_cutoff))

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
def _archive_visit(inside, h, E, states, costs, hashes, counts, meta, cut, tol):
    """Record an entry of the chain into the state ``inside`` (unsorted, Zobrist hash h, cost E).

    The archive keeps the K = len(costs) lowest-cost distinct states entered so far; meta = [size, index of the
    highest archived cost], and cut[0] is the lowest cost of an entered state the archive does not hold (dropped on
    arrival, or evicted by a lower one). Every entered state with cost below cut[0] is therefore in the archive. A
    state tied with the archived maximum when the archive is full is dropped, so ties at the cutoff show up as
    cut[0] equal to an archived cost. Costs within ``tol`` count as tied: the running cost of a state drifts by
    rounding between visits, and a revisit must still find the state, not look like a new one."""
    K = costs.shape[0]
    n = meta[0]
    if n == K and E > costs[meta[1]] + tol:  # above everything archived: cannot be in it, and is not added
        if E < cut[0]:
            cut[0] = E
        return
    for r in range(n):
        if hashes[r] == h:
            srt = np.sort(inside)
            same = True
            for t in range(srt.shape[0]):
                if states[r, t] != srt[t]:
                    same = False
                    break
            if same:
                counts[r] += 1
                return
    if n < K:
        states[n] = np.sort(inside)
        costs[n] = E
        hashes[n] = h
        counts[n] = 1
        if n == 0 or E > costs[meta[1]]:
            meta[1] = n
        meta[0] = n + 1
        return
    j = meta[1]
    if E < costs[j] - tol:  # evict the highest archived state
        if costs[j] < cut[0]:
            cut[0] = costs[j]
        states[j] = np.sort(inside)
        costs[j] = E
        hashes[j] = h
        counts[j] = 1
        top = 0
        for r in range(1, K):
            if costs[r] > costs[top]:
                top = r
        meta[1] = top
    elif E < cut[0]:  # tied with the archived maximum (within tol)
        cut[0] = E


@nb.njit(cache=True)
def _samc_kernel(linear, indptr, indices, wts, constant, occ0, levels, pi, n_iters, t0, eta, burn_in, thin, seed,
                 recompute_every, e_floor, archive_level, archive_size, zobrist, archive_tol):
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
    # the archive of the lowest distinct states entered at or below archive_level (see _archive_visit). It draws no
    # random numbers, so it leaves the chain unchanged.
    a_states = np.empty((archive_size, k), dtype=np.int64)
    a_costs = np.empty(archive_size)
    a_hashes = np.empty(archive_size, dtype=np.uint64)
    a_counts = np.zeros(archive_size, dtype=np.int64)
    a_meta = np.zeros(2, dtype=np.int64)
    a_cut = np.full(1, np.inf)
    h = np.uint64(0)
    for i in range(n):
        if occ[i]:
            h ^= zobrist[i]
    if archive_size > 0 and E <= archive_level:
        _archive_visit(inside, h, E, a_states, a_costs, a_hashes, a_counts, a_meta, a_cut, archive_tol)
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
                h ^= zobrist[i] ^ zobrist[j]
                if archive_size > 0 and E <= archive_level:
                    _archive_visit(inside, h, E, a_states, a_costs, a_hashes, a_counts, a_meta, a_cut, archive_tol)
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
            a_states[:a_meta[0]], a_costs[:a_meta[0]], a_counts[:a_meta[0]], a_cut[0])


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
    archive_size: int = 0,
    archive_level: float = np.inf,
) -> SAMCResult:
    """Run SAMC with swap moves on F_k for the given cost levels.

    ``thin`` > 0 stores every thin-th state after burn-in (for the surrogate fit); ``x0`` is a list of k occupied
    junctions (default: a uniformly random placement drawn with ``seed``, redrawn until its cost is at least
    ``e_floor``). With a finite ``e_floor`` every proposal below it is rejected, so the sampler never sees the
    states there: the truncation experiment of E2. The normalization still uses binom(n, k).

    With ``archive_size`` = K > 0, the chain also keeps an archive of the K lowest-cost distinct states it enters at
    cost <= ``archive_level``, with their exact costs and entry counts. ``archive_cutoff`` is the lowest cost of an
    entered state the archive dropped, so the archive holds every visited state below it (and at or below the
    level). Two uses: a census of a cost window (finite level, K large enough that nothing is dropped) and a bounded
    tail archive (level inf, K fixed). It draws no random numbers, so the chain is unchanged.
    """
    levels = np.asarray(levels, dtype=float)
    if levels.ndim != 1 or levels.size == 0 or np.any(np.diff(levels) <= 0):
        raise ValueError("levels must be a non-empty, strictly increasing sequence")
    if n_iters < 1 or burn_in < 0 or thin < 0:
        raise ValueError("need n_iters >= 1, burn_in >= 0 and thin >= 0")
    if t0 <= 0 or not 0.5 < eta <= 1:
        raise ValueError("need t0 > 0 and 0.5 < eta <= 1")
    if archive_size < 0:
        raise ValueError("archive_size must be nonnegative")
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
                       float(e_floor), float(archive_level), int(archive_size), _zobrist_keys(instance.n),
                       ARCHIVE_TOL * float(levels[-1] - levels[0] if levels.size > 1 else abs(levels[0]) or 1.0))
    theta, visited, counts, best_E, worst_E, best, accepted, samples, s_costs, s_regions, a_states, a_costs, \
        a_counts, a_cut = out
    exact = np.array([cost(instance, _bits(instance.n, row)) for row in a_states], dtype=float)
    order = np.argsort(exact, kind="stable")
    return SAMCResult(levels=levels, theta=theta, desired=pi, visited=visited, counts=counts, best_cost=float(best_E),
                      worst_cost=float(worst_E), best_state=best, acceptance_rate=accepted / n_iters, n_iters=int(n_iters),
                      log_size=log(comb(instance.n, instance.k)), samples=samples, sample_costs=s_costs,
                      sample_regions=s_regions, archive_states=a_states[order], archive_costs=exact[order],
                      archive_counts=a_counts[order], archive_cutoff=float(a_cut))


def _zobrist_keys(n: int) -> np.ndarray:
    """Fixed random 64-bit keys, one per junction; a state's hash is the XOR of its occupied junctions' keys. They
    come from their own generator, so the chain's random stream is untouched."""
    return np.random.default_rng(ZOBRIST_SEED).integers(0, 2**64 - 1, size=n, dtype=np.uint64, endpoint=True)


def _bits(n: int, occupied) -> np.ndarray:
    x = np.zeros(n, dtype=np.int8)
    x[np.asarray(occupied, dtype=np.int64)] = 1
    return x


def exact_log_g(costs, levels) -> np.ndarray:
    """log g_i from enumerated costs, binned like SAMC (-inf for empty subregions): the oracle for checks."""
    levels = np.asarray(levels, dtype=float)
    J = np.searchsorted(levels, np.asarray(costs, dtype=float), side="left")
    counts = np.bincount(J, minlength=levels.size + 1).astype(float)
    with np.errstate(divide="ignore"):
        return np.log(counts)
