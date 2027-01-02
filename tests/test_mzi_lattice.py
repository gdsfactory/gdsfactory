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


def _asymmetric_pitch_coupler(
    length: float, gap: float, west_dy: float, east_dy: float
) -> gf.Component:
    c = gf.Component("asymmetric_pitch_coupler")
    left = c << gf.components.coupler_symmetric(gap=gap, dy=west_dy)
    middle = c << gf.components.coupler_straight(length=length, gap=gap)
    right = c << gf.components.coupler_symmetric(gap=gap, dy=east_dy)
    left.connect("o2", middle["o1"])
    right.connect("o1", middle["o4"])
    c.add_port("o1", port=left["o3"])
    c.add_port("o2", port=left["o4"])
    c.add_port("o3", port=right["o3"])
    c.add_port("o4", port=right["o4"])
    c.flatten()
    return c


@gf.cell
def unequal_pitch_coupler(length: float, gap: float) -> gf.Component:
    return _asymmetric_pitch_coupler(length=length, gap=gap, west_dy=6.0, east_dy=4.0)


@gf.cell
def reversed_unequal_pitch_coupler(length: float, gap: float) -> gf.Component:
    return _asymmetric_pitch_coupler(length=length, gap=gap, west_dy=4.0, east_dy=6.0)


@gf.cell
def variable_unequal_pitch_coupler(length: float, gap: float) -> gf.Component:
    return _asymmetric_pitch_coupler(
        length=length, gap=gap, west_dy=6.0 + 2 * gap, east_dy=4.0 + gap
    )


@gf.cell
def fixed_input_pitch_mzi(
    delta_length: float = 10.0,
    splitter: gf.typings.ComponentSpecOrComponent = "coupler",
    combiner: gf.typings.ComponentSpecOrComponent = "coupler",
    with_splitter: bool = True,
) -> gf.Component:
    """Custom MZI that ignores `splitter` when `with_splitter=False`."""
    effective_splitter = (
        splitter if with_splitter else gf.components.coupler(length=10.0, gap=0.2)
    )
    return gf.components.mzi_coupler(
        delta_length=delta_length,
        splitter=effective_splitter,
        combiner=combiner,
        with_splitter=with_splitter,
    )


@gf.cell
def misoriented_lower_arm_mzi(
    delta_length: float = 10.0,
    splitter: gf.typings.ComponentSpecOrComponent = "coupler",
    combiner: gf.typings.ComponentSpecOrComponent = "coupler",
    with_splitter: bool = True,
) -> gf.Component:
    """Custom MZI whose `o2` coincides with the previous `o4` but faces east."""
    base = gf.components.mzi_coupler(
        delta_length=delta_length,
        splitter=splitter,
        combiner=combiner,
        with_splitter=with_splitter,
    )
    if with_splitter:
        return base
    c = gf.Component("misoriented_lower_arm_mzi")
    ref = c << base
    for port in ref.ports:
        if port.name == "o2":
            c.add_port(
                "o2",
                port.x,
                port.y,
                0.0,
                port.cross_section,
                port_type=port.port_type,
            )
        else:
            c.add_port(port.name, port=port)
    return c


def _assert_both_arms_connected(c: gf.Component, n_stages: int) -> None:
    assert sorted(p.name for p in c.ports) == ["o1", "o2", "o3", "o4"]
    assert len(c.insts) == n_stages
    for previous, stage in pairwise(c.insts):
        stage_input = gf.get_component(stage.cell.settings["splitter"])
        assert stage_input["o3"].y - stage_input["o4"].y == pytest.approx(
            previous["o3"].y - previous["o4"].y
        )
        for output, arm in (("o3", "o1"), ("o4", "o2")):
            assert previous[output].center == stage[arm].center
            assert previous[output].orientation == 0
            assert stage[arm].orientation == 180
    nets = {
        frozenset((net["p1"], net["p2"]))
        for net in c.get_netlist(on_dangling_port="error")["nets"]
    }
    expected_nets = {
        frozenset((f"{previous.name},{output}", f"{stage.name},{arm}"))
        for previous, stage in pairwise(c.insts)
        for output, arm in (("o3", "o1"), ("o4", "o2"))
    }
    assert nets == expected_nets
    assert len(c.get_polygons(merge=True)[gf.get_layer_tuple("WG")]) == 2
    assert c.stale_circuit_nets() == []


@pytest.mark.parametrize("n_stages", [2, 3, 4])
@pytest.mark.parametrize(
    "splitter",
    [
        "coupler",
        variable_pitch_coupler,
        unequal_pitch_coupler,
        reversed_unequal_pitch_coupler,
        variable_unequal_pitch_coupler,
    ],
)
def test_mzi_lattice_connects_both_arms(
    n_stages: int, splitter: gf.typings.ComponentSpec
) -> None:
    c = gf.components.mzi_lattice(
        coupler_lengths=(10.0, 20.0, 30.0, 40.0, 50.0)[: n_stages + 1],
        coupler_gaps=(0.2, 0.3, 0.25, 0.2, 0.28)[: n_stages + 1],
        delta_lengths=(10.0, 20.0, 30.0, 40.0)[:n_stages],
        splitter=splitter,
    )
    _assert_both_arms_connected(c, n_stages)


def test_mzi_lattice_unequal_pitch_zero_and_negative_delta_lengths() -> None:
    c = gf.components.mzi_lattice(
        coupler_lengths=(10.0, 20.0, 30.0, 40.0),
        coupler_gaps=(0.2, 0.3, 0.25, 0.2),
        delta_lengths=(-10.0, 0.0, 15.0),
        splitter=unequal_pitch_coupler,
    )
    _assert_both_arms_connected(c, n_stages=3)


@pytest.mark.parametrize(
    "mzi_name",
    [fixed_input_pitch_mzi.cell_name, misoriented_lower_arm_mzi.cell_name],
)
def test_mzi_lattice_raises_when_arms_cannot_meet(mzi_name: str) -> None:
    with pytest.raises(ValueError, match="lower arm does not meet"):
        gf.components.mzi_lattice(
            coupler_lengths=(10.0, 20.0, 30.0),
            coupler_gaps=(0.2, 0.3, 0.25),
            delta_lengths=(10.0, 20.0),
            mzi=mzi_name,
            splitter=unequal_pitch_coupler,
        )
