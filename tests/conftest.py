"""Shared fixtures for the test suite.

matplotlib must use its non-interactive "Agg" backend before pyplot is imported anywhere, so that modules which
plot can be imported and tested on a machine with no display.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)
import pytest  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PROJECT_DATA = REPO / "Project" / "Data" / "instances"
PILOT_RESULTS = REPO / "Project" / "Results" / "pilot"


@pytest.fixture(autouse=True)
def close_all_figures():
    """Closes every matplotlib figure after each test, so figures never leak between tests."""
    yield
    plt.close("all")


@pytest.fixture
def project_data() -> Path:
    """The project's instance folder (real and synthetic water networks)."""
    return PROJECT_DATA


@pytest.fixture
def pilot_results() -> Path:
    """The logged pilot results that regression tests re-derive."""
    return PILOT_RESULTS
