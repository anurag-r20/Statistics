"""
Stochastic-gradient samplers over LoRA adapter parameters (torch).

Target. With N training questions, adapter entries theta and the prior N(0, sigma0^2 I), the
potential is
    U(theta) = sum_i -log p_theta(y_i | x_i) + ||theta||^2 / (2 sigma0^2),
and the tempered posterior is pi_T(theta) proportional to exp(-U(theta) / T); T = 1 is the Bayes
posterior and T < 1 a "cold" posterior.

SGLD. The caller computes the gradient g_mean of the MEAN negative log-likelihood over a
minibatch of b questions drawn uniformly (so N * g_mean is an unbiased estimate of the gradient
of the summed NLL) and leaves it in p.grad. One step is

    theta <- theta - (eps / 2) (N * g_mean + theta / sigma0^2) + sqrt(eps * T) * xi,   xi ~ N(0, I),

the Euler step of d theta = -(1/2) grad U dt + sqrt(T) dW, whose stationary law is pi_T. The
mean-loss gradient is rescaled by N here, not in the loss, so the drift and the noise stay on the
same (summed) scale; the prior enters once. Updates and noise are float32 (the adapter's dtype).
With add_noise=False the step is plain gradient descent on U (the exploration stage of a
cyclical schedule).

Extension hooks. Samplers share the interface step(eps, add_noise, noise) and energy(mean_nll).
- SGHMC would add a momentum buffer per parameter in __init__ and use it in step().
- Replica-exchange SGLD would hold several adapter copies (one SGLD per temperature) and swap
  them with probability min(1, exp((1/T_lo - 1/T_hi)(U_lo - U_hi) - correction)) using the
  minibatch energies from energy(); the swap needs only these two methods.
Register new classes in SAMPLERS.
"""

from __future__ import annotations

import math

import torch


class SGLD:
    name = "sgld"

    def __init__(self, params, n_data: int, sigma0: float, temperature: float = 1.0, generator=None):
        self.params = list(params)
        if n_data < 1 or sigma0 <= 0 or temperature <= 0:
            raise ValueError("Require n_data >= 1, sigma0 > 0 and temperature > 0.")
        self.n_data, self.sigma0, self.temperature = int(n_data), float(sigma0), float(temperature)
        if generator is None:
            generator = torch.Generator(device=self.params[0].device)
        self.generator = generator

    @torch.no_grad()
    def step(self, eps: float, add_noise: bool = True, noise=None) -> None:
        """One update from the mean-loss gradients in p.grad. `noise`, if given, is a list of
        standard-normal tensors (one per parameter) used instead of drawing new ones."""
        if eps <= 0:
            raise ValueError("step size must be positive")
        scale = math.sqrt(eps * self.temperature)
        inv_var = 1.0 / self.sigma0 ** 2
        for i, p in enumerate(self.params):
            if p.grad is None:
                raise ValueError("a parameter has no gradient; call backward() on the mean NLL first")
            drift = self.n_data * p.grad + inv_var * p
            p.add_(drift, alpha=-0.5 * eps)
            if add_noise:
                xi = noise[i] if noise is not None else torch.randn(
                    p.shape, generator=self.generator, device=p.device, dtype=p.dtype)
                p.add_(xi, alpha=scale)

    @torch.no_grad()
    def energy(self, mean_nll: float) -> float:
        """Minibatch estimate of U(theta): N * mean NLL + ||theta||^2 / (2 sigma0^2)."""
        sq = sum(float((p.float() ** 2).sum()) for p in self.params)
        return self.n_data * float(mean_nll) + sq / (2.0 * self.sigma0 ** 2)


SAMPLERS = {"sgld": SGLD}
