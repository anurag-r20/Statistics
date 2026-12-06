"""Water-network sensor-placement instances, posed as quadratic knapsack problems (proposal Section 2.1).

The proposal writes the cost as

    C(x) = sum_i c_i x_i + sum_{(i,j) in E} w_ij (1 - x_i)(1 - x_j),    subject to |x| <= k,

with c_i the normalized demand plus a degree term and w_ij >= 0 the edge betweenness of pipe (i, j). The instance
files store the same cost expanded,

    C(x) = constant + sum_i values[i] x_i + sum_{(i,j)} v_ij x_i x_j,

so v_ij = w_ij, constant = sum w_ij and values[i] = c_i - W_i with W_i = sum_{j ~ i} w_ij. The loader keeps the
expanded form for evaluation and recovers c_i and W_i, which the worst-case penalty bound needs. Every knapsack
weight is 1, so the constraint counts sensors.

Data: Project/Data/instances/{real,synthetic}, exported unchanged from QOpt-Constraint-Handling commit 68b95c3
(pull requests #19 and #20).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "Data" / "instances"
KINDS = ("real", "synthetic")


@dataclass(frozen=True)
class QKPInstance:
    """A sensor-placement instance with unit weights: minimize C(x) subject to |x| <= k (or = k on F_k)."""

    name: str
    n: int
    k: int
    linear: np.ndarray            # values[i], shape (n,)
    edges: np.ndarray             # pipes (i, j) with i < j, shape (m, 2)
    weights: np.ndarray           # w_ij >= 0 per pipe, shape (m,)
    constant: float
    optimum: float | None = None  # stored Gurobi optimum of the |x| <= k problem
    optimal_solution: tuple[int, ...] | None = None
    network: str = ""
    path: Path | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        linear = np.asarray(self.linear, dtype=float)
        edges = np.asarray(self.edges, dtype=np.int64).reshape(-1, 2)
        weights = np.asarray(self.weights, dtype=float)
        if linear.shape != (self.n,):
            raise ValueError(f"{self.name}: expected {self.n} linear coefficients, got {linear.shape}")
        if weights.shape != (len(edges),):
            raise ValueError(f"{self.name}: {len(edges)} edges but {weights.shape} weights")
        if not 0 <= self.k <= self.n:
            raise ValueError(f"{self.name}: budget k={self.k} outside [0, {self.n}]")
        if len(edges) and (edges.min() < 0 or edges.max() >= self.n or np.any(edges[:, 0] >= edges[:, 1])):
            raise ValueError(f"{self.name}: every edge must be (i, j) with 0 <= i < j < n")
        if len({(int(i), int(j)) for i, j in edges}) != len(edges):
            raise ValueError(f"{self.name}: repeated edge")
        object.__setattr__(self, "linear", linear)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "weights", weights)

    @property
    def degree_weight(self) -> np.ndarray:
        """W_i = sum of w_ij over the pipes at junction i."""
        W = np.zeros(self.n)
        np.add.at(W, self.edges[:, 0], self.weights)
        np.add.at(W, self.edges[:, 1], self.weights)
        return W

    @property
    def c(self) -> np.ndarray:
        """The proposal's c_i = values[i] + W_i (the cost of a sensor at i before pipe savings)."""
        return self.linear + self.degree_weight

    def weight_matrix(self) -> np.ndarray:
        """Dense symmetric matrix with entries w_ij and w_ji = w_ij, zero diagonal."""
        Q = np.zeros((self.n, self.n))
        Q[self.edges[:, 0], self.edges[:, 1]] = self.weights
        Q[self.edges[:, 1], self.edges[:, 0]] = self.weights
        return Q

    def adjacency(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """CSR form (indptr, indices, weights) of the weighted pipe graph, both directions stored."""
        rows = np.concatenate([self.edges[:, 0], self.edges[:, 1]])
        cols = np.concatenate([self.edges[:, 1], self.edges[:, 0]])
        wts = np.concatenate([self.weights, self.weights])
        order = np.lexsort((cols, rows))
        rows, cols, wts = rows[order], cols[order], wts[order]
        indptr = np.zeros(self.n + 1, dtype=np.int64)
        np.add.at(indptr, rows + 1, 1)
        return np.cumsum(indptr), cols.astype(np.int64), wts


def cost(instance: QKPInstance, x) -> float | np.ndarray:
    """C(x) for one 0/1 vector of length n, or for each row of an (N, n) array."""
    X = np.asarray(x, dtype=float)
    single = X.ndim == 1
    X = np.atleast_2d(X)
    if X.shape[1] != instance.n:
        raise ValueError(f"expected vectors of length {instance.n}, got {X.shape[1]}")
    i, j = instance.edges[:, 0], instance.edges[:, 1]
    values = instance.constant + X @ instance.linear + (X[:, i] * X[:, j]) @ instance.weights
    return float(values[0]) if single else values


def load_instance(path: str | Path) -> QKPInstance:
    """Reads one instance file and checks it is a unit-weight minimization with nonnegative pipe weights."""
    path = Path(path)
    d = json.loads(path.read_text())
    n = int(d["num_items"])
    if d.get("sense", "maximize") != "minimize":
        raise ValueError(f"{path.name}: expected sense 'minimize', got {d.get('sense')!r}")
    if len(d["weights"]) != n or any(int(w) != 1 for w in d["weights"]):
        raise ValueError(f"{path.name}: every knapsack weight must be 1")
    terms = d.get("quadratic_values", [])
    pairs = np.array([sorted(t["items"]) for t in terms], dtype=np.int64).reshape(-1, 2)
    weights = np.array([float(t["value"]) for t in terms])
    if np.any(weights < 0):
        raise ValueError(f"{path.name}: a pipe weight is negative")
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    solution = d.get("optimal_solution")
    return QKPInstance(
        name=path.stem,
        n=n,
        k=int(d["capacity"]),
        linear=np.array(d["values"], dtype=float),
        edges=pairs[order],
        weights=weights[order],
        constant=float(d.get("constant", 0.0)),
        optimum=None if d.get("optimal_objective") is None else float(d["optimal_objective"]),
        optimal_solution=None if solution is None else tuple(int(i) for i in solution),
        network=str(d.get("network", "")),
        path=path,
    )


def instance_paths(kind: str = "all", data_dir: str | Path | None = None) -> list[Path]:
    """Instance files of one kind ('real', 'synthetic' or 'all'), sorted by number of junctions, then name."""
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    kinds = KINDS if kind == "all" else (kind,)
    if any(k not in KINDS for k in kinds):
        raise ValueError(f"kind must be one of {KINDS} or 'all', got {kind!r}")
    paths = [p for k in kinds for p in (root / k).glob("*.json")]

    def size(p: Path) -> int:
        token = next((t for t in p.stem.split("_") if t.endswith("nodes")), "0nodes")
        return int(token[:-5])

    return sorted(paths, key=lambda p: (size(p), p.name))
