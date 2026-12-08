"""The hardware circuits of E4 and their simulation in Qiskit (proposal Section 3, E4; Section 2.10).

Qubit q holds x_q, so Qiskit's little-endian bitstrings index states by sum_q x_q 2^q, as ``qaoa`` does on the
full space. Each circuit is the statevector model of ``qaoa`` written as gates, and the noiseless circuit is checked
against that model amplitude by amplitude (tests/test_mcqaoa_circuits.py):

* ``dicke_state``: the split-and-cyclic-shift preparation of |D^n_k> (Baertschi and Eidenbenz 2019), from
  |0^{n-k} 1^k>;
* ``ring_xy_layer``: one trotter step of the ring XY mixer, ``qaoa.RingTrotterMixer`` as gates: XX+YY rotations on
  the ring's edges in ``qaoa.ring_layers`` order (Qiskit's XXPlusYYGate(theta) is e^{-i theta/2 (XX+YY)/2}, so
  the step e^{i (beta/scale) (XX+YY)/2} is XXPlusYYGate(-2 beta / scale));
* ``quadratic_phase``: e^{-i gamma q~(x)} for q~ = (q - q_lo) / (q_hi - q_lo) and a quadratic
  q = b_0 + sum b_i x_i + sum b_ij x_i x_j: a phase gate P(-gamma' b_i) per junction and a controlled phase
  CP(-gamma' b_ij) per pair, gamma' = gamma / (q_hi - q_lo), up to a global phase;
* ``penalty_circuit``: |+>^n, the phase of C + rho (|x| - k)^2 (every pair coupled by 2 rho) scaled over
  {0,1}^n, and the transverse-field mixer e^{i (beta/n) X_q} = RX(-2 beta / n).

The noisy simulation runs the transpiled circuits on Aer with a fake IBM device's noise model and coupling map.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import XXPlusYYGate

from mcqaoa.instances import QKPInstance
from mcqaoa.qaoa import ring_layers
from mcqaoa.surrogate import Surrogate


# ---------------------------------------------------------------- state preparation
def _scs(qc: QuantumCircuit, top: int, m: int) -> None:
    """Split-and-cyclic-shift SCS_{top, m} on qubits top - m, ..., top - 1 (0-based; ``top`` is the paper's l)."""
    last = top - 1
    # the two-qubit block on (last - 1, last)
    qc.cx(last - 1, last)
    qc.cry(2 * np.arccos(np.sqrt(1 / top)), last, last - 1)
    qc.cx(last - 1, last)
    # the three-qubit blocks on (last - i, last - i + 1, last), i = 2..m
    for i in range(2, m + 1):
        qc.cx(last - i, last)
        _ccry(qc, 2 * np.arccos(np.sqrt(i / top)), last, last - i + 1, last - i)
        qc.cx(last - i, last)


def _ccry(qc: QuantumCircuit, theta: float, a: int, b: int, t: int) -> None:
    """RY(theta) on t controlled by a and b, with 4 CNOTs. X RY(phi) X = RY(-phi), so the sequence
    RY(theta/4) CX(a,t) RY(-theta/4) CX(b,t) RY(theta/4) CX(a,t) RY(-theta/4) CX(b,t) rotates t by
    (theta/4) (1 - (-1)^a + (-1)^(a+b) - (-1)^b), which is theta for a = b = 1 and 0 otherwise: a uniformly
    controlled rotation with angles (0, 0, 0, theta) (Moettoenen et al. 2004), exact because RY is real."""
    for phi, c in ((theta / 4, a), (-theta / 4, b), (theta / 4, a), (-theta / 4, b)):
        qc.ry(phi, t)
        qc.cx(c, t)


def dicke_state(n: int, k: int) -> QuantumCircuit:
    """|D^n_k>: the uniform superposition of the weight-k strings on n qubits."""
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    qc = QuantumCircuit(n, name=f"D{n},{k}")
    if k == 0:
        return qc
    for q in range(n - k, n):
        qc.x(q)
    for top in range(n, 1, -1):
        m = min(k, top - 1)
        if m >= 1:
            _scs(qc, top, m)
    return qc


# ---------------------------------------------------------------- layers
def ring_xy_layer(qc: QuantumCircuit, beta: float, n: int, scale: float) -> None:
    for layer in ring_layers(n):
        for i, j in layer:
            qc.append(XXPlusYYGate(-2.0 * beta / scale, 0.0), [i, j])


def quadratic_phase(qc: QuantumCircuit, gamma: float, q: Surrogate, span: float) -> None:
    """e^{-i gamma (q - q_lo) / span} up to a global phase."""
    g = gamma / span
    for i in range(q.n):
        if q.b[i] != 0:
            qc.p(-g * q.b[i], i)
    for (i, j), w in zip(q.pairs.tolist(), q.bij.tolist()):
        if w != 0:
            qc.cp(-g * w, i, j)


def cost_quadratic(instance: QKPInstance) -> Surrogate:
    """C itself as a quadratic: constant + sum linear_i x_i + sum over pipes w_ij x_i x_j."""
    return Surrogate(n=instance.n, b0=float(instance.constant), b=np.asarray(instance.linear, dtype=float),
                     pairs=np.asarray(instance.edges, dtype=np.int64), bij=np.asarray(instance.weights, dtype=float),
                     pattern="cost")


def penalty_quadratic(instance: QKPInstance, rho: float) -> Surrogate:
    """C + rho (|x| - k)^2 as a quadratic: |x|^2 = sum x_i + 2 sum_{i<j} x_i x_j."""
    n, k = instance.n, instance.k
    Q = np.zeros((n, n))
    Q[instance.edges[:, 0], instance.edges[:, 1]] = instance.weights
    i, j = np.triu_indices(n, 1)
    bij = Q[i, j] + 2.0 * rho
    return Surrogate(n=n, b0=float(instance.constant + rho * k * k),
                     b=np.asarray(instance.linear, dtype=float) + rho * (1 - 2 * k),
                     pairs=np.column_stack([i, j]).astype(np.int64), bij=bij, pattern="penalty")


# ---------------------------------------------------------------- whole circuits
def xy_circuit(n: int, k: int, q: Surrogate, span: float, theta, scale: float, measure: bool = True) -> QuantumCircuit:
    """Dicke state, then p layers of the phase of q (scaled by ``span``) and the trotterized ring mixer."""
    theta = np.asarray(theta, dtype=float)
    p = theta.size // 2
    qc = QuantumCircuit(n)
    qc.compose(dicke_state(n, k), inplace=True)
    for gamma, beta in zip(theta[:p], theta[p:]):
        quadratic_phase(qc, gamma, q, span)
        ring_xy_layer(qc, beta, n, scale)
    if measure:
        qc.measure_all()
    return qc


def penalty_circuit(instance: QKPInstance, rho: float, span: float, theta, measure: bool = True) -> QuantumCircuit:
    theta = np.asarray(theta, dtype=float)
    p = theta.size // 2
    n = instance.n
    q = penalty_quadratic(instance, rho)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for gamma, beta in zip(theta[:p], theta[p:]):
        quadratic_phase(qc, gamma, q, span)
        qc.rx(-2.0 * beta / n, range(n))
    if measure:
        qc.measure_all()
    return qc


def counts_to_probabilities(counts: dict, n: int) -> np.ndarray:
    """Shot counts keyed by bitstrings (qubit n-1 first) as a distribution over the index sum_q x_q 2^q."""
    p = np.zeros(1 << n)
    for bits, c in counts.items():
        p[int(bits.replace(" ", ""), 2)] += c
    return p / p.sum()
