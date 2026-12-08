"""Angle training for E3 (proposal Section 2.7): SPSA, SGLD driven by SPSA gradients, and COBYLA.

Every trainer gets the same budget of loss evaluations, one evaluation being one circuit run with its shots, and
the evaluations spent choosing the starting point (the TQA scan) and calibrating SPSA's gain count toward it.

SPSA (Spall 1992, 1998) is the Robbins--Monro recursion of the course's ``Stochastic_Approximation`` with a
two-evaluation gradient estimate: with Delta_t a vector of independent signs,

    g_t = (L(theta + c_t Delta_t) - L(theta - c_t Delta_t)) / (2 c_t) * Delta_t,
    theta_{t+1} = theta_t - a_t g_t,     a_t = a / (t + A)^0.602,  c_t = c / t^0.101.

The gain a is calibrated as Spall recommends, so that the first steps move the angles by about ``step0``.

SGLD driven by SPSA gradients (Welling and Teh 2011; Roy et al. 2022) adds Langevin noise to the same recursion:

    theta_{t+1} = theta_t - eps_t g_t + sqrt(2 eps_t T_t) xi_t,    eps_t = a_t,  T_t = T_0 / ln(t + e).

The shot noise in g_t adds about eps_t Var(g_t) / 2 to the temperature, with Var(g_t) per component about
(Var L_+ + Var L_-) / (4 c_t^2) from the two evaluations; ``effective_temperature`` reports T_t plus that term.
With Spall's gains eps_t / c_t^2 ~ t^-0.4 while T_t falls only logarithmically, so T_t is the temperature that
counts.

COBYLA (Powell 1994, SciPy's implementation) is the reference outside the course; it sees the same noisy loss.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.optimize import minimize

LossFn = Callable[[np.ndarray], tuple[float, float]]  # theta -> (estimate, variance of the estimate)

ALPHA, GAMMA = 0.602, 0.101  # Spall's gain exponents


class BudgetExhausted(Exception):
    pass


class Budget:
    """Counts loss evaluations and records every estimate; raises ``BudgetExhausted`` past the limit."""

    def __init__(self, loss: LossFn, limit: int) -> None:
        if limit < 1:
            raise ValueError("the budget must allow at least one evaluation")
        self.loss, self.limit = loss, limit
        self.used = 0
        self.values: list[float] = []

    @property
    def left(self) -> int:
        return self.limit - self.used

    def __call__(self, theta) -> tuple[float, float]:
        if self.used >= self.limit:
            raise BudgetExhausted
        self.used += 1
        value, var = self.loss(np.asarray(theta, dtype=float))
        self.values.append(value)
        return value, var


@dataclass
class TrainResult:
    theta: np.ndarray
    evals: int
    losses: np.ndarray                      # every loss estimate, in the order evaluated
    theta0: np.ndarray
    iterations: int = 0
    gain: float = float("nan")               # SPSA's calibrated a
    temperature: np.ndarray = field(default_factory=lambda: np.empty(0))            # SGLD: T_t
    effective_temperature: np.ndarray = field(default_factory=lambda: np.empty(0))  # T_t + eps_t Var(g_t) / 2


def tqa_scan(budget: Budget, angles: Callable[[float], np.ndarray], dts) -> tuple[np.ndarray, float]:
    """The TQA start: the step dt of the grid with the lowest loss estimate (one evaluation each)."""
    best, best_dt = None, None
    for dt in dts:
        value, _ = budget(angles(dt))
        if best is None or value < best:
            best, best_dt = value, dt
    return angles(best_dt), float(best_dt)


def _spsa_gradient(budget: Budget, theta, c_t, rng):
    delta = rng.choice((-1.0, 1.0), size=theta.size)
    plus, var_p = budget(theta + c_t * delta)
    minus, var_m = budget(theta - c_t * delta)
    return (plus - minus) / (2.0 * c_t) * delta, (var_p + var_m) / (4.0 * c_t ** 2)


def spsa(budget: Budget, theta0, rng: np.random.Generator, c: float = 0.1, step0: float = 0.1,
         A_fraction: float = 0.1, calibration: int = 5, T0: float | None = None) -> TrainResult:
    """SPSA, or with ``T0`` SGLD driven by SPSA gradients, until the budget is spent. Returns the last iterate."""
    theta0 = np.asarray(theta0, dtype=float)
    theta = theta0.copy()
    start = budget.used
    n_iter = max((budget.left - 2 * calibration) // 2, 0)
    A = A_fraction * n_iter
    try:
        g = [_spsa_gradient(budget, theta, c, rng)[0] for _ in range(calibration)]
        mag = float(np.mean(np.abs(g))) if g else 0.0
    except BudgetExhausted:
        mag = 0.0
    a = step0 * (A + 1) ** ALPHA / mag if mag > 0 else step0 * (A + 1) ** ALPHA
    temps, eff = [], []
    t = 0
    try:
        while budget.left >= 2:  # an iteration needs both evaluations; an odd remainder is left unspent
            t += 1
            a_t, c_t = a / (t + A) ** ALPHA, c / t ** GAMMA
            g_t, var_g = _spsa_gradient(budget, theta, c_t, rng)
            theta = theta - a_t * g_t
            if T0 is not None:
                T_t = T0 / np.log(t + np.e)
                theta = theta + np.sqrt(2.0 * a_t * T_t) * rng.standard_normal(theta.size)
                temps.append(T_t)
                eff.append(T_t + a_t * var_g / 2.0)
    except BudgetExhausted:
        t -= 1
    return TrainResult(theta=theta, evals=budget.used - start, losses=np.array(budget.values[start:]),
                       theta0=theta0, iterations=t, gain=a, temperature=np.array(temps),
                       effective_temperature=np.array(eff))


def cobyla(budget: Budget, theta0, rhobeg: float = 0.1, min_restart: int = 20) -> TrainResult:
    """COBYLA on the noisy loss, restarted from its best point whenever it stops early (on a noisy loss its trust
    region shrinks well before the budget is spent), until the budget is spent. Returns the best point seen."""
    theta0 = np.asarray(theta0, dtype=float)
    start = budget.used
    seen: list[tuple[float, np.ndarray]] = []

    def f(x):
        value, _ = budget(x)
        seen.append((value, np.array(x, dtype=float)))
        return value

    x = theta0
    restarts = 0
    try:
        while budget.left >= min_restart:
            minimize(f, x, method="COBYLA", options=dict(rhobeg=rhobeg, maxiter=budget.left, tol=1e-6))
            x = min(seen, key=lambda s: s[0])[1]
            restarts += 1
    except BudgetExhausted:
        pass
    theta = min(seen, key=lambda s: s[0])[1] if seen else theta0
    return TrainResult(theta=theta, evals=budget.used - start, losses=np.array(budget.values[start:]),
                       theta0=theta0, iterations=restarts)
