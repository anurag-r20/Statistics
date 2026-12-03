from __future__ import annotations

import numpy as np
import pytest

from schedules import constant_plan, cyclical_plan, evenly_spaced, make_plan


def test__evenly_spaced__given_range__returns_distinct_indices_ending_at_last() -> None:
    # ARRANGE / ACT
    idx = evenly_spaced(100, 400, 6)

    # ASSERT
    assert len(set(idx.tolist())) == 6
    assert idx[-1] == 399 and idx[0] >= 100
    assert np.all(np.diff(idx) == 50)


def test__constant_plan__given_burn_in__keeps_draws_only_after_burn_in_with_noise_everywhere() -> None:
    # ARRANGE / ACT
    plan = constant_plan(n_steps=1000, eps=1e-5, burn_in=200, n_draws=32)

    # ASSERT
    assert len(plan.keep) == 32 and plan.keep.min() >= 200 and plan.keep[-1] == 999
    assert np.all(plan.eps == 1e-5) and plan.noise.all()


def test__cyclical_plan__given_four_cycles__restarts_at_eps0_and_decays_within_each_cycle() -> None:
    # ARRANGE / ACT
    plan = cyclical_plan(n_steps=400, eps0=2e-5, n_cycles=4, explore_frac=0.25, n_draws=8)

    # ASSERT: cosine schedule, eps[t] = eps0/2 (cos(pi r) + 1) with r = (t mod 100) / 100.
    np.testing.assert_allclose(plan.eps[[0, 100, 200, 300]], 2e-5)
    np.testing.assert_allclose(plan.eps[50], 1e-5)
    assert np.all(np.diff(plan.eps[:100]) < 0)
    assert plan.cycle[99] == 0 and plan.cycle[100] == 1


def test__cyclical_plan__given_explore_fraction__has_no_noise_and_no_draws_in_exploration_stage() -> None:
    # ARRANGE / ACT
    plan = cyclical_plan(n_steps=400, eps0=1e-5, n_cycles=4, explore_frac=0.25, n_draws=8)
    r = (np.arange(400) % 100) / 100

    # ASSERT
    assert not plan.noise[r < 0.25].any() and plan.noise[r >= 0.25].all()
    assert len(plan.keep) == 8
    assert np.all(r[plan.keep] >= 0.25)
    assert np.bincount(plan.cycle[plan.keep]).tolist() == [2, 2, 2, 2]


@pytest.mark.parametrize("kwargs", [dict(n_steps=401, eps0=1e-5, n_cycles=4, explore_frac=0.25, n_draws=8),
                                    dict(n_steps=400, eps0=1e-5, n_cycles=4, explore_frac=0.25, n_draws=6),
                                    dict(n_steps=400, eps0=1e-5, n_cycles=4, explore_frac=1.0, n_draws=8)])
def test__cyclical_plan__given_incompatible_settings__raises(kwargs) -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError):
        cyclical_plan(**kwargs)


def test__make_plan__given_unknown_schedule__raises() -> None:
    # ACT / ASSERT
    with pytest.raises(ValueError):
        make_plan("linear", 100, 1e-5, 4)
