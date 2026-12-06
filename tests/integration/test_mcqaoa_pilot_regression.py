"""Regression against the logged pilot table (Project/Results/pilot/wdn_gap_pilot_run2.txt, proposal Section 1).

The pilot used its own enumeration and bitmask mixer (Project/Scripts/pilot/wdn_gap_pilot.py). The project code
re-derives the same minimum gaps from today's instances, so a change to the instances, the normalization or the
transforms shows up here. The log prints three significant figures and the refinement can land on a slightly
different s, so gaps are compared to 1%.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mcqaoa import transforms as T
from mcqaoa.feasible import FeasibleSpace, XYMixer, complete_pairs, feasible_costs
from mcqaoa.instances import load_instance
from mcqaoa.spectrum import minimum_gap

pytestmark = pytest.mark.integration

LOG = "wdn_gap_pilot_run2.txt"
NETWORKS = ["wdn_anytown_22nodes_3cap", "wdn_nineteen_pipe_14nodes_7cap"]
TRANSFORMS = {
    "std": T.scale_to_unit,
    "a=1": lambda E: T.multicanonical(E, 1.0),
    "a=0.5": lambda E: T.multicanonical(E, 0.5),
    "pow.5": lambda E: T.concave_power(E, 0.5),
    "pow.25": lambda E: T.concave_power(E, 0.25),
}


def logged_gaps(path: Path) -> dict[tuple[str, str, str], float]:
    """{(instance, mixer, transform): gap} from the pilot log."""
    out, name = {}, None
    for line in path.read_text().splitlines():
        if line and not line.startswith(" "):
            name = line.split(":")[0]
        elif line.strip().startswith(("complete-XY", "pipe-XY")):
            mixer = line.split()[0]
            for t, g in re.findall(r"(\S+): ([0-9.e+-]+)@s=", line):
                out[(name, mixer, t)] = float(g)
    return out


@pytest.mark.parametrize("network", NETWORKS)
@pytest.mark.parametrize("mixer", ["complete-XY", "pipe-XY"])
def test__minimum_gap__given_pilot_network__reproduces_logged_pilot_gaps(network: str, mixer: str,
                                                                          pilot_results: Path,
                                                                          project_data: Path) -> None:
    # ARRANGE
    logged = logged_gaps(pilot_results / LOG)
    inst = load_instance(project_data / "real" / f"{network}.json")
    space = FeasibleSpace(inst.n, inst.k)
    E = feasible_costs(inst, space)
    pairs = complete_pairs(inst.n) if mixer == "complete-XY" else inst.edges
    HM = XYMixer(space, pairs).hamiltonian()

    # ACT
    gaps = {t: minimum_gap(HM, f(E)).gap for t, f in TRANSFORMS.items()}

    # ASSERT
    for t, g in gaps.items():
        assert g == pytest.approx(logged[(network, mixer, t)], rel=1e-2), t
