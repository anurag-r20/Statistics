from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import aslinearoperator

from mcqaoa.feasible import FeasibleSpace, XYMixer, complete_pairs
from mcqaoa.spectrum import DENSE_MAX, band_gap_at, gap_at, lowest_two, minimum_band_gap, minimum_gap

# Two levels: H_M = -X (ground energy -1) and f = (0, 1) give H(s) = [[0, -(1-s)], [-(1-s), s]], whose gap is
# sqrt(s^2 + 4 (1-s)^2). Its derivative 2s - 8(1-s) vanishes at s = 0.8, where the gap is sqrt(0.8).
X_MIXER = -np.array([[0.0, 1.0], [1.0, 0.0]])
F_TWO = np.array([0.0, 1.0])


def two_level_gap(s: float) -> float:
    return float(np.sqrt(s**2 + 4 * (1 - s) ** 2))


@pytest.mark.parametrize("s", [0.0, 0.3, 0.8, 1.0])
def test__gap_at__given_two_level_system__matches_closed_form(s: float) -> None:
    # ACT
    g = gap_at(X_MIXER, F_TWO, s)

    # ASSERT
    assert g == pytest.approx(two_level_gap(s))


def test__minimum_gap__given_two_level_system__finds_closed_form_minimum() -> None:
    """Known oracle: minimum sqrt(0.8) at s = 0.8 (header comment)."""
    # ACT
    r = minimum_gap(X_MIXER, F_TWO)

    # ASSERT
    assert r.gap == pytest.approx(np.sqrt(0.8), rel=1e-9)
    assert r.s == pytest.approx(0.8, abs=1e-4)
    assert r.final_gap == pytest.approx(1.0)


def random_symmetric(N: int, seed: int) -> np.ndarray:
    M = np.random.default_rng(seed).normal(size=(N, N))
    return (M + M.T) / 2


@pytest.mark.parametrize("form", ["dense", "sparse", "operator"])
def test__lowest_two__given_large_matrix_in_any_form__matches_dense_eigvalsh(form: str) -> None:
    """Differential oracle: Lanczos (above DENSE_MAX) and the dense solver agree on the two lowest eigenvalues."""
    # ARRANGE
    H = random_symmetric(DENSE_MAX + 50, seed=1)
    expected = np.linalg.eigvalsh(H)[:2]
    given = {"dense": H, "sparse": sp.csr_matrix(H), "operator": aslinearoperator(H)}[form]

    # ACT
    e0, e1 = lowest_two(given)

    # ASSERT
    assert (e0, e1) == pytest.approx(tuple(expected), rel=1e-8)


@pytest.mark.parametrize("form", ["dense", "sparse", "operator"])
def test__gap_at__given_mixer_in_any_form__gives_the_same_gap(form: str) -> None:
    # ARRANGE
    HM = random_symmetric(40, seed=2)
    f = np.random.default_rng(3).uniform(size=40)
    given = {"dense": HM, "sparse": sp.csr_matrix(HM), "operator": aslinearoperator(HM)}[form]

    # ACT
    g = gap_at(given, f, 0.4)

    # ASSERT
    ev = np.linalg.eigvalsh(0.6 * HM + np.diag(0.4 * f))
    assert g == pytest.approx(ev[1] - ev[0], rel=1e-8)


def test__gap_at__given_mismatched_costs__raises_value_error() -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError, match="does not match"):
        gap_at(X_MIXER, np.zeros(3), 0.5)


def test__lowest_two__given_one_state__raises_value_error() -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError, match="two states"):
        lowest_two(np.zeros((1, 1)))


# ---------------------------------------------------------------- the band gap (flat fill rule)


def test__band_gap_at__given_one_level__equals_the_ordinary_gap() -> None:
    # ARRANGE
    HM, f = random_symmetric(40, 3), np.random.default_rng(3).random(40)

    # ACT / ASSERT
    assert band_gap_at(HM, f, 0.6, 1) == pytest.approx(gap_at(HM, f, 0.6))


@pytest.mark.parametrize("D", [2, 5])
def test__band_gap_at__given_small_matrix__matches_dense_eigvalsh(D: int) -> None:
    """Oracle: E_D - E_0 from numpy's dense eigvalsh of (1 - s) H_M + s diag(f)."""
    # ARRANGE
    HM, f, s = random_symmetric(30, 4), np.random.default_rng(4).random(30), 0.45
    ev = np.linalg.eigvalsh((1 - s) * HM + s * np.diag(f))

    # ACT
    g = band_gap_at(HM, f, s, D)

    # ASSERT
    assert g == pytest.approx(ev[D] - ev[0])


def test__band_gap_at__given_large_sparse_matrix__matches_dense_eigvalsh() -> None:
    # ARRANGE
    N = DENSE_MAX + 50
    HM, f, s = random_symmetric(N, 5), np.random.default_rng(5).random(N), 0.3
    ev = np.linalg.eigvalsh((1 - s) * HM + s * np.diag(f))

    # ACT
    g = band_gap_at(sp.csr_matrix(HM), f, s, 4)

    # ASSERT
    assert g == pytest.approx(ev[4] - ev[0], abs=1e-8)


def test__minimum_band_gap__given_degenerate_bottom__stays_open_where_the_ordinary_gap_closes() -> None:
    """A diagonal f with three states tied at 0: the ordinary gap closes as s -> 1, but the gap above the band of
    three stays near f_(4) - f_(1) = 0.5 at the end."""
    # ARRANGE
    HM = -np.ones((6, 6)) / 5 + np.eye(6) / 5  # complete graph, ground energy -1
    f = np.array([0.0, 0.0, 0.0, 0.5, 0.8, 1.0])

    # ACT
    ordinary = minimum_gap(HM, f)
    band = minimum_band_gap(HM, f, 3)

    # ASSERT
    assert ordinary.gap < 0.05
    assert band.final_gap == pytest.approx(0.5)
    assert band.gap > 0.2


@pytest.mark.parametrize("eps", [1e-3, 1e-2, 1e-1], ids=["eps1e-3", "eps1e-2", "eps1e-1"])
def test__gap_at__given_perturbed_costs__moves_by_at_most_twice_s_times_the_sup_error(eps: float) -> None:
    """T5 (paper eq. weyl), metamorphic: replacing f by f + d moves each eigenvalue of H(s) by at most s ||d||_inf
    (Weyl), so the gap moves by at most 2 s ||d||_inf at every s and the minimum gap by at most 2 ||d||_inf."""
    # ARRANGE
    rng = np.random.default_rng(7)
    HM = XYMixer(FeasibleSpace(7, 3), complete_pairs(7)).hamiltonian().toarray()
    f = rng.uniform(size=HM.shape[0])
    d = rng.uniform(-eps, eps, size=f.size)
    sup = float(np.max(np.abs(d)))
    ss = np.linspace(0.0, 1.0, 101)

    # ACT
    exact = np.array([gap_at(HM, f, s) for s in ss])
    moved = np.array([gap_at(HM, f + d, s) for s in ss])

    # ASSERT
    assert np.all(np.abs(moved - exact) <= 2 * ss * sup + 1e-12)
    assert abs(moved.min() - exact.min()) <= 2 * sup + 1e-12
