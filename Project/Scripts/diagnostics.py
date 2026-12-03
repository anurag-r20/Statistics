"""
MCMC output diagnostics for many scalar quantities at once (numpy only).

Input chains are arrays of shape (m, n) or (m, n, q): m chains of n draws of q quantities (for
example the log-probability of the correct answer of q test questions along each chain).

- autocorrelation: within-chain sample autocorrelation by FFT, averaged over chains.
- ess: effective sample size with the multi-chain autocorrelation estimate and Geyer's
  initial monotone positive-pair truncation (Vehtari et al., 2021, without rank normalisation).
- split_rhat: Gelman-Rubin potential scale reduction on chains split in half.

Thinning or few draws make these estimates crude; with n = 32 draws per chain they indicate
gross failures (draws that barely move, or chains that disagree), not precise ESS values.

Note: chains must target the same distribution. SGLD runs from different training subsets
(different seeds of the data) target different posteriors, so R-hat across them is not a
convergence diagnostic; use chains that share the training data.
"""

from __future__ import annotations

import numpy as np


def _as3d(chains):
    x = np.asarray(chains, dtype=float)
    if x.ndim == 1:
        x = x[None, :, None]
    elif x.ndim == 2:
        x = x[:, :, None]
    if x.ndim != 3:
        raise ValueError("chains must have shape (n,), (m, n) or (m, n, q)")
    return x


def autocovariance(chains) -> np.ndarray:
    """(m, n, q) within-chain autocovariance at lags 0..n-1 (biased estimator, divided by n)."""
    x = _as3d(chains)
    m, n, q = x.shape
    xc = x - x.mean(axis=1, keepdims=True)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(xc, n=size, axis=1)
    return np.fft.irfft(f * np.conj(f), n=size, axis=1)[:, :n, :] / n


def autocorrelation(chains) -> np.ndarray:
    """(n, q) autocorrelation at lags 0..n-1, averaged over chains. Constant quantities give nan."""
    acov = autocovariance(chains)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (acov / acov[:, :1, :]).mean(axis=0)


def ess(chains) -> np.ndarray:
    """(q,) effective sample size of each quantity's mean over all m*n draws."""
    x = _as3d(chains)
    m, n, q = x.shape
    acov = autocovariance(x)
    chain_var = acov[:, 0, :] * n / (n - 1)
    w = chain_var.mean(axis=0)
    var_plus = w * (n - 1) / n
    if m > 1:
        var_plus = var_plus + x.mean(axis=1).var(axis=0, ddof=1)
    out = np.full(q, np.nan)
    for j in range(q):
        if not var_plus[j] > 0:
            continue
        rho = 1.0 - (w[j] - acov[:, :, j].mean(axis=0)) / var_plus[j]
        rho[0] = 1.0
        # Geyer: sum consecutive pairs while positive, enforcing monotone decrease.
        tau, prev = -1.0, np.inf
        for t in range(0, n - 1, 2):
            pair = rho[t] + rho[t + 1]
            if pair <= 0:
                break
            pair = min(pair, prev)
            tau += 2.0 * pair
            prev = pair
        out[j] = m * n / max(tau, 1.0 / np.log10(m * n + 1))
    return out


def split_rhat(chains) -> np.ndarray:
    """(q,) split-R-hat: each chain is cut into halves and the classic Gelman-Rubin statistic is
    computed on the 2m half-chains. Values near 1 indicate agreement; > 1.01-1.1 flags problems."""
    x = _as3d(chains)
    m, n, q = x.shape
    half = n // 2
    if half < 2:
        raise ValueError("need at least 4 draws per chain")
    parts = np.concatenate([x[:, :half, :], x[:, n - half:, :]], axis=0)
    w = parts.var(axis=1, ddof=1).mean(axis=0)
    b = half * parts.mean(axis=1).var(axis=0, ddof=1)
    var_plus = (half - 1) / half * w + b / half
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(var_plus / w)
