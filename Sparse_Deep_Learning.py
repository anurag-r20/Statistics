"""
Sparse deep neural networks with a mixture Gaussian prior (Sun, Song and Liang, 2022; Sun, Xiong
and Liang, 2021), written with NumPy.

Network. Layer widths d_0 (inputs), d_1, ..., d_H (outputs):

    a_0 = x,   z_l = a_{l-1} W_l + b_l,   a_l = psi(z_l) (hidden layers),   output z_H,

with a Gaussian (regression), Bernoulli (one logit) or softmax (several logits) likelihood.

Prior. Every weight and bias beta_j is independently drawn from

    beta_j ~ (1 - lam) N(0, var0) + lam N(0, var1),     var0 << var1,

a narrow spike and a broad slab. The slab (inclusion) probability of a value b is

    q(b) = lam phi_1(b) / (lam phi_1(b) + (1 - lam) phi_0(b)),

and q(b) > 1/2 exactly when |b| exceeds

    t = sqrt( 2 log[(1 - lam) sqrt(var1) / (lam sqrt(var0))] / (1/var0 - 1/var1) ).

The gradient of the log prior is  -b [q(b) / var1 + (1 - q(b)) / var0].

Training. The loss per observation is

    L(beta) = mean_i NLL_i(beta) - (eta / n) log p0(beta) + (wd / 2) ||beta||^2,

with prior weight eta (eta = 1 is the posterior; ramping eta up from 0 is prior annealing) and an
optional plain weight decay wd. Minibatch SGD with momentum m and learning rate lr minimises L:

    v <- m v - lr grad L(beta) + N(0, 2 (1 - m) lr tau / n),     beta <- beta + v.

With temperature tau = 0 this is SGD; with tau > 0 it is SGHMC for exp(-n L / tau) (friction
1 - m, no gradient-noise correction), the sampler used for prior annealing by Sun, Xiong and
Liang (2021). After training, weights with |beta_j| <= t are set to zero, and the kept weights are
refined with the zero pattern fixed. An input variable is selected when at least one path of
nonzero weights connects it to the output.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional, Union

import numpy as np
from scipy.special import expit, log_softmax, softmax

Schedule = Union[float, Callable[[int], float]]
ACTIVATIONS = ("tanh", "relu")
FAMILIES = ("gaussian", "bernoulli", "softmax")


# ---------------------------------------------------------------- network


@dataclass
class Network:
    weights: list            # W_l with shape (d_{l-1}, d_l)
    biases: list             # b_l with shape (d_l,)
    activation: str = "tanh"
    family: str = "gaussian"
    noise_var: float = 1.0   # Gaussian family only: the error variance in the likelihood

    @property
    def sizes(self) -> list:
        return [self.weights[0].shape[0]] + [W.shape[1] for W in self.weights]

    def params(self) -> list:
        """All parameter arrays (weights, then biases). They are the network's own arrays, so
        updating them in place updates the network."""
        return self.weights + self.biases

    def copy(self) -> "Network":
        return Network([W.copy() for W in self.weights], [b.copy() for b in self.biases],
                       self.activation, self.family, self.noise_var)


def init_network(sizes, activation: str = "tanh", family: str = "gaussian", noise_var: float = 1.0,
                 seed=None, dtype=np.float64) -> Network:
    """Random weights N(0, g / d_{l-1}), with g = 1 for tanh (LeCun) and g = 2 for ReLU (He), and
    zero biases. Use an output width of 1 for the Gaussian and Bernoulli families."""
    if activation not in ACTIVATIONS or family not in FAMILIES:
        raise ValueError(f"activation must be one of {ACTIVATIONS} and family one of {FAMILIES}.")
    if len(sizes) < 2 or min(sizes) < 1:
        raise ValueError("Need at least an input and an output layer, each of width >= 1.")
    if family in ("gaussian", "bernoulli") and sizes[-1] != 1:
        raise ValueError("The Gaussian and Bernoulli families use one output unit.")
    rng = np.random.default_rng(seed)
    gain = 1.0 if activation == "tanh" else 2.0
    weights = [(rng.standard_normal((a, b)) * np.sqrt(gain / a)).astype(dtype) for a, b in zip(sizes[:-1], sizes[1:])]
    biases = [np.zeros(b, dtype=dtype) for b in sizes[1:]]
    return Network(weights, biases, activation, family, noise_var)


def _activate(z, name):
    return np.tanh(z) if name == "tanh" else np.maximum(z, 0)


def _activation_grad(z, a, name):
    return 1 - a * a if name == "tanh" else (z > 0).astype(z.dtype)


def _forward(net: Network, X):
    """Output z_H and the list of (input to layer l, pre-activation z_l, activation a_l)."""
    cache, a = [], X
    for l, (W, b) in enumerate(zip(net.weights, net.biases)):
        z = a @ W + b
        out = z if l == len(net.weights) - 1 else _activate(z, net.activation)
        cache.append((a, z, out))
        a = out
    return a, cache


def _as_target(net: Network, y):
    if net.family == "softmax":
        return np.asarray(y, dtype=np.int64)
    return np.asarray(y, dtype=net.weights[0].dtype).reshape(-1, 1)


def _nll_and_dout(net: Network, out, y):
    """Summed negative log likelihood (constants dropped) and its gradient in the output z_H."""
    if net.family == "gaussian":
        r = out - y
        return float(0.5 * np.sum(r * r) / net.noise_var), r / net.noise_var
    if net.family == "bernoulli":
        return float(np.sum(np.logaddexp(0, out) - y * out)), expit(out) - y
    logp = log_softmax(out, axis=1)
    rows = np.arange(len(y))
    dout = np.exp(logp)
    dout[rows, y] -= 1
    return float(-np.sum(logp[rows, y])), dout


def nll_and_grad(net: Network, X, y):
    """Summed negative log likelihood over the rows of X and its gradient, as a list matching
    net.params(): gradients of the weights, then of the biases."""
    X = np.asarray(X, dtype=net.weights[0].dtype)
    out, cache = _forward(net, X)
    loss, delta = _nll_and_dout(net, out, _as_target(net, y))
    gW, gb = [None] * len(net.weights), [None] * len(net.weights)
    for l in range(len(net.weights) - 1, -1, -1):
        a_in, z, a_out = cache[l]
        if l < len(net.weights) - 1:
            delta = delta * _activation_grad(z, a_out, net.activation)
        gW[l] = a_in.T @ delta
        gb[l] = delta.sum(axis=0)
        if l > 0:
            delta = delta @ net.weights[l].T
    return loss, gW + gb


def predict(net: Network, X, chunk: int = 10_000):
    """Mean response (Gaussian), P(y = 1) (Bernoulli) or class probabilities (softmax)."""
    X = np.asarray(X, dtype=net.weights[0].dtype)
    outs = [_forward(net, X[i:i + chunk])[0] for i in range(0, len(X), chunk)]
    out = np.concatenate(outs) if outs else np.empty((0, net.sizes[-1]))
    if net.family == "gaussian":
        return out[:, 0]
    if net.family == "bernoulli":
        return expit(out[:, 0])
    return softmax(out, axis=1)


def nll(net: Network, X, y, chunk: int = 10_000) -> float:
    """Summed negative log likelihood (constants dropped), evaluated in chunks of rows."""
    X = np.asarray(X, dtype=net.weights[0].dtype)
    y = np.asarray(y)
    total = 0.0
    for i in range(0, len(X), chunk):
        out, _ = _forward(net, X[i:i + chunk])
        total += _nll_and_dout(net, out, _as_target(net, y[i:i + chunk]))[0]
    return total


def mse(net: Network, X, y) -> float:
    return float(np.mean((predict(net, X) - np.asarray(y)) ** 2))


def error_rate(net: Network, X, y) -> float:
    """Misclassification rate of the most probable class."""
    p = predict(net, X)
    label = (p > 0.5).astype(int) if net.family == "bernoulli" else np.argmax(p, axis=1)
    return float(np.mean(label != np.asarray(y)))


# ---------------------------------------------------------------- mixture Gaussian prior


@dataclass(frozen=True)
class MixturePrior:
    lam: float    # prior slab probability lambda_n
    var0: float   # spike variance sigma_0^2
    var1: float   # slab variance sigma_1^2

    def __post_init__(self):
        if not 0 < self.lam < 1 or not 0 < self.var0 < self.var1:
            raise ValueError("Require 0 < lam < 1 and 0 < var0 < var1.")


def inclusion_probability(b, lam: float, var0: float, var1: float):
    """q(b) = P(slab | beta = b), from its log odds
    log[lam / (1 - lam)] + (1/2) log(var0 / var1) + (b^2 / 2)(1/var0 - 1/var1)."""
    b = np.asarray(b)
    log_odds = np.log(lam / (1 - lam)) + 0.5 * np.log(var0 / var1) + 0.5 * b * b * (1 / var0 - 1 / var1)
    return expit(log_odds)


def log_mixture_prior(b, lam: float, var0: float, var1: float) -> float:
    """Sum over the entries of b of log[(1 - lam) N(b; 0, var0) + lam N(b; 0, var1)]."""
    b = np.asarray(b, dtype=float)
    spike = np.log1p(-lam) - 0.5 * np.log(2 * np.pi * var0) - 0.5 * b * b / var0
    slab = np.log(lam) - 0.5 * np.log(2 * np.pi * var1) - 0.5 * b * b / var1
    return float(np.sum(np.logaddexp(spike, slab)))


def mixture_prior_grad(b, lam: float, var0: float, var1: float):
    """Gradient of log p0 at b: -b [q(b) / var1 + (1 - q(b)) / var0]."""
    q = inclusion_probability(b, lam, var0, var1)
    return -b * (q / var1 + (1 - q) / var0)


def mixture_threshold(lam: float, var0: float, var1: float) -> float:
    """The |b| above which q(b) > 1/2 (the pruning threshold of Sun, Song and Liang, 2022)."""
    log_ratio = np.log((1 - lam) / lam * np.sqrt(var1 / var0))
    if log_ratio <= 0:
        raise ValueError("q(b) > 1/2 for every b: this prior has no positive pruning threshold.")
    return float(np.sqrt(2 * log_ratio / (1 / var0 - 1 / var1)))


# ---------------------------------------------------------------- training


def _value(s: Schedule, epoch: int) -> float:
    return float(s(epoch)) if callable(s) else float(s)


def ramp(start_value: float, end_value: float, start: int, end: int) -> Callable[[int], float]:
    """Schedule equal to start_value until epoch `start`, linear to end_value at epoch `end`, and
    end_value afterwards."""
    if end <= start:
        return lambda e: start_value if e < start else end_value
    return lambda e: start_value + (end_value - start_value) * min(max((e - start) / (end - start), 0.0), 1.0)


@dataclass
class TrainHistory:
    epochs: list = field(default_factory=list)
    records: list = field(default_factory=list)   # what the callback returned at those epochs


def train(
    net: Network,
    X,
    y,
    n_epochs: int,
    batch_size: int,
    lr: Schedule,
    momentum: float = 0.9,
    prior: Optional[MixturePrior] = None,
    prior_weight: Schedule = 1.0,
    var0: Optional[Schedule] = None,
    temperature: Schedule = 0.0,
    weight_decay: Schedule = 0.0,
    masks: Optional[list] = None,
    seed=None,
    callback: Optional[Callable[[int, Network], dict]] = None,
    record_every: int = 1,
) -> TrainHistory:
    """
    Train net in place by minibatch SGD with momentum (SGHMC when the temperature is positive) on
    the loss L of the module docstring. Every argument typed Schedule is a constant or a function
    of the epoch (0, 1, ...) evaluated at the start of that epoch; var0 overrides prior.var0 (for
    annealing the spike variance). Minibatches are drawn without replacement within an epoch.

    masks (a list of boolean arrays matching net.params()) fixes the zero pattern: masked entries
    are set to zero and stay zero. callback(epoch, net) is called after epochs record_every - 1,
    2 record_every - 1, ... and the last one; its return values are stored in the history.
    """
    X = np.asarray(X, dtype=net.weights[0].dtype)
    y = np.asarray(y)
    n = len(X)
    if n < 1 or not 1 <= batch_size <= n or n_epochs < 0 or not 0 <= momentum < 1:
        raise ValueError("Require n >= 1, 1 <= batch_size <= n, n_epochs >= 0 and 0 <= momentum < 1.")
    rng = np.random.default_rng(seed)
    params = net.params()
    velocity = [np.zeros_like(p) for p in params]
    if masks is not None:
        for p, m in zip(params, masks):
            p *= m
    history = TrainHistory()

    for epoch in range(n_epochs):
        step, eta, tau, wd = (_value(s, epoch) for s in (lr, prior_weight, temperature, weight_decay))
        v0 = None
        if prior is not None and eta > 0:
            v0 = prior.var0 if var0 is None else _value(var0, epoch)
            # The spike adds curvature eta / (n var0); heavy-ball momentum is stable only if
            # lr * curvature < 2 (1 + momentum).
            if step * eta / (n * v0) >= 2 * (1 + momentum):
                raise ValueError(f"Step {step:g} is unstable for spike variance {v0:g} (epoch {epoch}).")
        noise_sd = np.sqrt(2 * (1 - momentum) * step * tau / n) if tau > 0 else 0.0
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            _, grads = nll_and_grad(net, X[idx], y[idx])
            scale = 1.0 / len(idx)
            for i, (p, g, v) in enumerate(zip(params, grads, velocity)):
                g = g * scale
                if v0 is not None:
                    g = g - (eta / n) * mixture_prior_grad(p, prior.lam, v0, prior.var1)
                if wd > 0:
                    g = g + wd * p
                v *= momentum
                v -= step * g
                if noise_sd > 0:
                    v += noise_sd * rng.standard_normal(p.shape, dtype=p.dtype)
                p += v
                if masks is not None:
                    p *= masks[i]
                    v *= masks[i]
        if callback is not None and ((epoch + 1) % record_every == 0 or epoch == n_epochs - 1):
            history.epochs.append(epoch + 1)
            history.records.append(callback(epoch, net))
    return history


# ---------------------------------------------------------------- sparsification and selection


def prune(net: Network, threshold: float) -> list:
    """Set every parameter with |beta_j| <= threshold to zero and return the masks of kept entries
    (matching net.params())."""
    masks = []
    for p in net.params():
        m = np.abs(p) > threshold
        p *= m
        masks.append(m)
    return masks


def n_nonzero(net: Network) -> int:
    """Number of nonzero weights and biases."""
    return int(sum(np.count_nonzero(p) for p in net.params()))


def selected_inputs(net: Network) -> np.ndarray:
    """Boolean array over the input variables: True if some path of nonzero weights connects the
    input to an output unit. Computed backwards: a unit is live if a nonzero weight joins it to a
    live unit of the next layer, starting from the output units."""
    live = np.ones(net.sizes[-1], dtype=bool)
    for W in reversed(net.weights):
        live = (W != 0).astype(np.int64) @ live.astype(np.int64) > 0
    return live


def first_layer_inputs(net: Network) -> np.ndarray:
    """Inputs with at least one nonzero first-layer weight (the rule of the authors' code, which
    ignores whether the path continues to the output)."""
    return np.any(net.weights[0] != 0, axis=1)


def bic(net: Network, X, y) -> float:
    """-2 log likelihood + k log n, with k the number of nonzero weights and biases. For the
    Gaussian family the error variance is profiled out (sigma^2 = RSS / n) and counted in k."""
    n = len(X)
    k = n_nonzero(net)
    if net.family == "gaussian":
        rss = float(np.sum((predict(net, X) - np.asarray(y)) ** 2))
        return n * np.log(2 * np.pi * rss / n) + n + (k + 1) * np.log(n)
    return 2 * nll(net, X, y) + k * np.log(n)


if __name__ == "__main__":
    # Small example: y depends on x_0 and x_1 only. Each of five restarts of a 5-8-1 network is
    # trained under the prior, pruned at the threshold and refined; the smallest BIC is kept.
    rng = np.random.default_rng(0)
    X = rng.standard_normal((1000, 5))
    y = np.sin(2 * X[:, 0]) + X[:, 1] + 0.3 * rng.standard_normal(1000)
    prior = MixturePrior(lam=1e-4, var0=1e-4, var1=1.0)
    t = mixture_threshold(prior.lam, prior.var0, prior.var1)
    for restart in range(5):
        net = init_network([5, 8, 1], seed=restart, noise_var=0.09)
        train(net, X, y, n_epochs=300, batch_size=100, lr=0.01, prior=prior, seed=restart + 10)
        masks = prune(net, t)
        train(net, X, y, n_epochs=100, batch_size=100, lr=0.01, masks=masks, seed=restart + 20)
        print(f"restart {restart}: selected inputs {np.flatnonzero(selected_inputs(net))}, "
              f"{n_nonzero(net)} nonzero, training MSE {mse(net, X, y):.4f}, BIC {bic(net, X, y):.1f}")
