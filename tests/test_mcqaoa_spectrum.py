from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import aslinearoperator

from mcqaoa.spectrum import DENSE_MAX, gap_at, lowest_two, minimum_gap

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
