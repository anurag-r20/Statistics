"""
Temperature scaling (Guo et al., 2017) for multiple-choice probabilities (numpy and scipy only).

Given choice probabilities p_ik (zero-padded beyond question i's n_i choices), the scaled
probabilities are
    q_ik(T) = exp(log p_ik / T) / sum_{j <= n_i} exp(log p_ij / T),
which keeps the predicted answer and changes only the confidence. T is fitted by minimising
the negative log-likelihood of the correct choices on a calibration set; T > 1 softens
over-confident predictions. Probabilities are clipped at EPS before taking logs, so a valid
choice whose probability underflowed to 0 stays finite.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

EPS = 1e-12


def _valid(probs, n_choices):
    probs = np.asarray(probs, dtype=float)
    if n_choices is None:
        return probs, probs > 0
    k = np.arange(probs.shape[1])
    return probs, k[None, :] < np.asarray(n_choices)[:, None]


def apply_temperature(probs, temperature: float, n_choices=None) -> np.ndarray:
    """Temperature-scaled probabilities; invalid (padding) entries stay 0."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    probs, valid = _valid(probs, n_choices)
    z = np.where(valid, np.log(np.clip(probs, EPS, None)) / temperature, -np.inf)
    z = z - z.max(axis=1, keepdims=True)
    e = np.where(valid, np.exp(z), 0.0)
    return e / e.sum(axis=1, keepdims=True)


def scaled_nll(probs, labels, temperature: float, n_choices=None) -> float:
    q = apply_temperature(probs, temperature, n_choices)
    labels = np.asarray(labels, dtype=int)
    return float(-np.mean(np.log(np.clip(q[np.arange(len(labels)), labels], EPS, None))))


def fit_temperature(probs, labels, n_choices=None, bounds=(0.05, 20.0)) -> dict:
    """Temperature minimising the calibration NLL, searched over log T in log(bounds).
    Returns the temperature and the NLL before (T = 1) and after scaling."""
    res = minimize_scalar(lambda lt: scaled_nll(probs, labels, float(np.exp(lt)), n_choices),
                          bounds=(np.log(bounds[0]), np.log(bounds[1])), method="bounded",
                          options={"xatol": 1e-6})
    t = float(np.exp(res.x))
    return {"temperature": t, "nll_before": scaled_nll(probs, labels, 1.0, n_choices),
            "nll_after": scaled_nll(probs, labels, t, n_choices),
            "at_bound": bool(np.isclose(t, bounds[0], rtol=1e-3) or np.isclose(t, bounds[1], rtol=1e-3))}
