"""
Step-size schedules and draw-retention plans for SG-MCMC runs (pure numpy, no torch).

A Plan fixes, for every iteration t = 0..n_steps-1, the step size eps[t], whether Langevin noise
is injected (noise[t]) and the iterations after which the current state is retained as a
posterior draw (keep). Two plans are provided.

Constant step (Welling and Teh, 2011):
    eps[t] = eps, noise everywhere; after a burn-in, n_draws states evenly spaced over the rest
    of the run are kept, the last one at the final iteration.

Cyclical step (Zhang et al., 2020, cSG-MCMC): the run is split into n_cycles cycles of length
L = n_steps / n_cycles. With r = (t mod L) / L in [0, 1),
    eps[t] = (eps0 / 2) (cos(pi r) + 1),
so each cycle starts at eps0 and decays towards 0. The first explore_frac of each cycle is an
exploration stage without noise (an SGD-like move to a new region); the rest is a sampling
stage with noise, in which n_draws / n_cycles states are kept, evenly spaced and ending at the
cycle's last iteration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Plan:
    eps: np.ndarray      # (n_steps,) step size at each iteration
    noise: np.ndarray    # (n_steps,) bool, inject Langevin noise at this iteration
    keep: np.ndarray     # sorted iteration indices whose post-update state is retained
    cycle: np.ndarray    # (n_steps,) cycle index (all zero for a constant plan)
    kind: str

    @property
    def n_steps(self) -> int:
        return len(self.eps)

    def describe(self) -> dict:
        return {"kind": self.kind, "n_steps": self.n_steps, "n_draws": int(len(self.keep)),
                "keep": [int(k) for k in self.keep], "eps_first": float(self.eps[0]),
                "eps_min": float(self.eps.min()), "eps_max": float(self.eps.max()),
                "noise_fraction": float(self.noise.mean())}


def evenly_spaced(start: int, stop: int, n: int) -> np.ndarray:
    """n distinct iteration indices in [start, stop), evenly spaced and ending at stop - 1."""
    length = stop - start
    if n < 1 or n > length:
        raise ValueError(f"cannot place {n} draws in {length} iterations")
    return np.array([start + int(round((k + 1) * length / n)) - 1 for k in range(n)])


def constant_plan(n_steps: int, eps: float, burn_in: int, n_draws: int) -> Plan:
    if eps <= 0 or not 0 <= burn_in < n_steps:
        raise ValueError("Require eps > 0 and 0 <= burn_in < n_steps.")
    return Plan(np.full(n_steps, float(eps)), np.ones(n_steps, dtype=bool),
                evenly_spaced(burn_in, n_steps, n_draws), np.zeros(n_steps, dtype=int), "constant")


def cyclical_plan(n_steps: int, eps0: float, n_cycles: int, explore_frac: float, n_draws: int) -> Plan:
    if eps0 <= 0 or n_cycles < 1 or n_steps % n_cycles:
        raise ValueError("Require eps0 > 0, n_cycles >= 1 and n_steps divisible by n_cycles.")
    if not 0 <= explore_frac < 1 or n_draws % n_cycles:
        raise ValueError("Require 0 <= explore_frac < 1 and n_draws divisible by n_cycles.")
    length = n_steps // n_cycles
    t = np.arange(n_steps)
    r = (t % length) / length
    eps = 0.5 * eps0 * (np.cos(math.pi * r) + 1.0)
    noise = r >= explore_frac
    keep = []
    for c in range(n_cycles):
        first_sampling = c * length + int(math.ceil(explore_frac * length))
        keep.extend(evenly_spaced(first_sampling, (c + 1) * length, n_draws // n_cycles))
    return Plan(eps, noise, np.array(keep), t // length, "cyclical")


def make_plan(schedule: str, n_steps: int, eps: float, n_draws: int, burn_in: int = 0,
              n_cycles: int = 4, explore_frac: float = 0.25) -> Plan:
    if schedule == "constant":
        return constant_plan(n_steps, eps, burn_in, n_draws)
    if schedule == "cyclical":
        return cyclical_plan(n_steps, eps, n_cycles, explore_frac, n_draws)
    raise ValueError(f"unknown schedule {schedule!r}")
