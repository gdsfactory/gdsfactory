"""Tests for multi-stage mzi_lattice."""

from __future__ import annotations

from itertools import pairwise

import gdsfactory as gf
import pytest


def test_mzi_lattice_default_two_couplers() -> None:
    c = gf.components.mzi_lattice()
    assert sorted(p.name for p in c.ports) == ["o1", "o2", "o3", "o4"]
    assert len(c.insts) == 1


@gf.cell
def variable_pitch_coupler(length: float, gap: float) -> gf.Component:
    return gf.components.coupler(length=length, gap=gap, dy=3.0 + 2 * gap)


@pytest.mark.parametrize("n_stages", [2, 3, 4])
@pytest.mark.parametrize("splitter", ["coupler", variable_pitch_coupler])
def test_mzi_lattice_connects_both_arms(
    n_stages: int, splitter: gf.typings.ComponentSpec
) -> None:
    c = gf.components.mzi_lattice(
        coupler_lengths=(10.0, 20.0, 30.0, 40.0, 50.0)[: n_stages + 1],
        coupler_gaps=(0.2, 0.3, 0.25, 0.2, 0.28)[: n_stages + 1],
        delta_lengths=(10.0, 20.0, 30.0, 40.0)[:n_stages],
        splitter=splitter,
    )
    assert sorted(p.name for p in c.ports) == ["o1", "o2", "o3", "o4"]
    assert len(c.insts) == n_stages
    for previous, stage in pairwise(c.insts):
        assert stage.cell.settings["splitter"] == previous.cell.settings["combiner"]
        for output, arm in (("o3", "o1"), ("o4", "o2")):
            assert previous[output].center == stage[arm].center
            assert previous[output].orientation == 0
            assert stage[arm].orientation == 180
    assert len(c.get_polygons(merge=True)[gf.get_layer_tuple("WG")]) == 2
    assert len(c.get_netlist()["nets"]) == 2 * (n_stages - 1)
    assert c.stale_circuit_nets() == []
