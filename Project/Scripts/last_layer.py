"""
Bayesian last layer on frozen LLM features (numpy and scipy only).

For question i with frozen final-position feature h_i in R^d and n_i choices, the choice
logits are z_ik = h_i' w_k for k < n_i, where w_k is the output-layer row of answer letter k.
With W = (w_1, ..., w_K) and the prior W ~ N(W0, sigma0^2 I) centred at the pretrained rows,

    log pi(W) = sum_i [ z_{i,y_i} - log sum_{k<n_i} exp(z_ik) ] - ||W - W0||^2 / (2 sigma0^2) + const,

a Bayesian multinomial logistic regression: log-concave, with gradient
    grad_W log pi = sum_i (e_{y_i} - p_i) h_i' - (W - W0) / sigma0^2
and Hessian of -log pi
    H = sum_i (diag(p_i) - p_i p_i') kron h_i h_i' + I / sigma0^2.

Parameters are flattened row by row, theta = vec(W) of length K*d. Rows never used by the
training data (letters beyond every training question's choices) keep their prior.

Reference sampler: Metropolis-adjusted Langevin (MALA) in whitened coordinates
    theta = theta_map + V diag(lambda)^(-1/2) u,
where V, lambda are the eigenvectors and eigenvalues of H at the MAP. In u the posterior is close
to N(0, I), so one step size suits every direction; the Metropolis-Hastings correction (the
repository's metropolis_hastings with an asymmetric proposal) makes the chain exact whatever the
preconditioner. The step size is adapted only during burn-in, towards 57% acceptance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

import common  # noqa: F401  (puts the repository root on sys.path)
from Metropolis_Hastings import metropolis_hastings


@dataclass
class LLData:
    H: np.ndarray            # (n, d) features, float64
    y: np.ndarray            # (n,) correct choice index
    n_choices: np.ndarray    # (n,)
    K: int                   # number of letter rows in W (>= max n_choices)

    @property
    def mask(self) -> np.ndarray:
        return np.arange(self.K)[None, :] < self.n_choices[:, None]

    def subset(self, idx) -> "LLData":
        return LLData(self.H[idx], self.y[idx], self.n_choices[idx], self.K)


def make_data(H, y, n_choices, K=None) -> LLData:
    n_choices = np.asarray(n_choices, dtype=int)
    return LLData(np.asarray(H, dtype=float), np.asarray(y, dtype=int), n_choices,
                  int(K or n_choices.max()))


def _logits(W, data: LLData) -> np.ndarray:
    return np.where(data.mask, data.H @ W.T, -np.inf)


def choice_probs(theta, data: LLData) -> np.ndarray:
    """(n, K) choice probabilities, zero beyond each question's choices."""
    W = np.asarray(theta, dtype=float).reshape(data.K, -1)
    z = _logits(W, data)
    return np.exp(z - logsumexp(z, axis=1, keepdims=True))


def log_lik(theta, data: LLData) -> float:
    W = np.asarray(theta, dtype=float).reshape(data.K, -1)
    z = _logits(W, data)
    return float(np.sum(z[np.arange(len(data.y)), data.y] - logsumexp(z, axis=1)))


def grad_log_lik(theta, data: LLData, idx=None) -> np.ndarray:
    """Flattened sum over idx (all questions if None, repeats allowed) of grad log p(y_i | x_i)."""
    d = data if idx is None else data.subset(idx)
    r = -choice_probs(theta, d)
    r[np.arange(len(d.y)), d.y] += 1.0
    return (r.T @ d.H).ravel()


def log_post(theta, data: LLData, theta0, sigma0: float) -> float:
    diff = np.asarray(theta, dtype=float) - theta0
    return log_lik(theta, data) - diff @ diff / (2.0 * sigma0 ** 2)


def grad_log_post(theta, data: LLData, theta0, sigma0: float) -> np.ndarray:
    return grad_log_lik(theta, data) - (np.asarray(theta, dtype=float) - theta0) / sigma0 ** 2


def sgmcmc_gradients(data: LLData, theta0, sigma0: float):
    """(grad_log_prior, grad_loglik) in the form taken by Stochastic_Gradient_MCMC.sgld/sghmc:
    grad_log_prior(theta) and grad_loglik(theta, idx) summed over the minibatch idx."""
    return (lambda theta: -(theta - theta0) / sigma0 ** 2,
            lambda theta, idx: grad_log_lik(theta, data, idx))


def hessian(theta, data: LLData, sigma0: float) -> np.ndarray:
    """(K*d, K*d) Hessian of -log pi at theta."""
    P = choice_probs(theta, data)
    K, d = data.K, data.H.shape[1]
    Hm = np.zeros((K * d, K * d))
    for a in range(K):
        for b in range(a, K):
            wgt = P[:, a] * ((a == b) - P[:, b])
            if not np.any(wgt):
                continue
            block = (data.H * wgt[:, None]).T @ data.H
            Hm[a * d:(a + 1) * d, b * d:(b + 1) * d] = block
            if b != a:
                Hm[b * d:(b + 1) * d, a * d:(a + 1) * d] = block.T
    Hm[np.diag_indices_from(Hm)] += 1.0 / sigma0 ** 2
    return Hm


def find_map(data: LLData, theta0, sigma0: float, x0=None, tol: float = 1e-9) -> dict:
    """MAP estimate by L-BFGS on -log pi (strictly convex, so the optimum is unique)."""
    x0 = np.array(theta0 if x0 is None else x0, dtype=float)
    res = minimize(lambda t: -log_post(t, data, theta0, sigma0), x0,
                   jac=lambda t: -grad_log_post(t, data, theta0, sigma0), method="L-BFGS-B",
                   options={"maxiter": 20000, "gtol": tol, "ftol": 1e-15, "maxcor": 30})
    return {"theta": res.x, "success": bool(res.success), "n_iter": int(res.nit),
            "grad_norm": float(np.linalg.norm(grad_log_post(res.x, data, theta0, sigma0))),
            "message": str(res.message)}


# ---------------------------------------------------------------- whitened MALA reference


@dataclass
class Whitening:
    """theta = center + basis @ (u * scale): basis = eigenvectors of H, scale = lambda^(-1/2)."""
    center: np.ndarray
    basis: np.ndarray
    eigvals: np.ndarray

    @property
    def scale(self) -> np.ndarray:
        return 1.0 / np.sqrt(self.eigvals)

    def to_theta(self, u):
        return self.center + (np.asarray(u) * self.scale) @ self.basis.T

    def to_u(self, theta):
        return ((np.asarray(theta) - self.center) @ self.basis) / self.scale


def whitening_from_hessian(center, Hm) -> Whitening:
    lam, V = np.linalg.eigh(Hm)
    if lam.min() <= 0:
        raise ValueError("Hessian is not positive definite")
    return Whitening(np.asarray(center, dtype=float), V, lam)


class _Memo:
    """Remember f(x) for the last few x (MALA evaluates each state's gradient twice)."""

    def __init__(self, f, size: int = 4):
        self.f, self.size, self.cache = f, size, []

    def __call__(self, x):
        key = x.tobytes()
        for k, v in self.cache:
            if k == key:
                return v
        v = self.f(x)
        self.cache = [(key, v)] + self.cache[: self.size - 1]
        return v


def mala_in_whitened(log_target_theta, grad_theta, wh: Whitening, u0, n_samples: int, step: float,
                     thin: int = 1, rng=None):
    """MALA on u with target pi(theta(u)); returns the repository's MHResult (samples in u)."""
    lt = _Memo(lambda u: log_target_theta(wh.to_theta(u)))
    gu = _Memo(lambda u: (grad_theta(wh.to_theta(u)) @ wh.basis) * wh.scale)

    def propose(u, r):
        return u + 0.5 * step * gu(u) + np.sqrt(step) * r.standard_normal(u.size)

    def log_q(u_to, u_from):
        diff = u_to - u_from - 0.5 * step * gu(u_from)
        return -diff @ diff / (2.0 * step)

    return metropolis_hastings(lt, u0, n_samples, propose=propose, log_proposal=log_q,
                               burn_in=0, thin=thin, seed=rng)


def reference_chains(log_target_theta, grad_theta, wh: Whitening, n_chains: int = 4, n_samples: int = 2000,
                     thin: int = 10, burn_in: int = 2000, step0: float | None = None,
                     adapt_block: int = 100, overdispersion: float = 2.0, seed: int = 0) -> dict:
    """
    Several whitened-MALA chains from overdispersed starts u0 ~ N(0, overdispersion^2 I).
    During burn-in the step is adapted after every adapt_block iterations,
    step <- step * exp(2 (acceptance - 0.574)); afterwards it is fixed, so the stored draws come
    from a time-homogeneous Metropolis-Hastings chain.
    Returns samples in u (n_chains, n_samples, D), the final steps and acceptance rates.
    """
    D = wh.center.size
    step0 = step0 or 1.65 ** 2 * D ** (-1.0 / 3.0)
    out_u, steps, acc, burn_acc = [], [], [], []
    for c in range(n_chains):
        rng = np.random.default_rng([seed, c])
        u = overdispersion * rng.standard_normal(D)
        step, accepted = step0, []
        for _ in range(max(1, burn_in // adapt_block)):
            res = mala_in_whitened(log_target_theta, grad_theta, wh, u, adapt_block, step, rng=rng)
            u = res.samples[-1]
            accepted.append(res.acceptance_rate)
            step *= float(np.exp(2.0 * (res.acceptance_rate - 0.574)))
        res = mala_in_whitened(log_target_theta, grad_theta, wh, u, n_samples, step, thin=thin, rng=rng)
        out_u.append(res.samples)
        steps.append(step)
        acc.append(res.acceptance_rate)
        burn_acc.append(float(np.mean(accepted)))
    return {"u": np.stack(out_u), "step": steps, "acceptance": acc, "burn_in_acceptance": burn_acc}


def predictive_probs(thetas, data: LLData, batch: int = 64) -> np.ndarray:
    """Posterior predictive: average of choice_probs over the rows of thetas (probabilities, not logits)."""
    thetas = np.atleast_2d(thetas)
    total = np.zeros((len(data.y), data.K))
    for s in range(0, len(thetas), batch):
        W = thetas[s:s + batch].reshape(-1, data.K, data.H.shape[1])      # (b, K, d)
        z = np.einsum("nd,bkd->bnk", data.H, W)
        z = np.where(data.mask[None], z, -np.inf)
        total += np.exp(z - logsumexp(z, axis=2, keepdims=True)).sum(axis=0)
    return total / len(thetas)
