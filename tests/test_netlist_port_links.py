"""Netlist port linking for via_stack, bump_pad, mzi_lattice, and spiral_racetrack_heater_doped."""

from __future__ import annotations

import warnings

import pytest

import gdsfactory as gf


@pytest.mark.parametrize(
    "cell_name",
    [
        "via_stack",
        "via_stack_heater_m2",
        "via_stack_m1_mtop",
        "via_stack_slab_m3",
        "via_stack_with_offset",
        "via_stack_with_offset_m1_m3",
        "via_stack_with_offset_ppp_m1",
    ],
)
def test_via_stack_links_ports_into_netlist(cell_name: str) -> None:
    c = getattr(gf.components, cell_name)()
    nl = c.get_netlist()
    assert sorted(nl["ports"]) == ["e1", "e2", "e3", "e4"]
    assert len(nl["nets"]) == 0


def test_via_stack_multi_layer_ports_linked() -> None:
    c = gf.components.via_stack(
        layers=("M1", "M2", "MTOP"),
        vias=("via1", "via2", None),
        layer_to_port_orientations={"M1": [180, 0], "MTOP": [180, 0]},
    )
    nl = c.get_netlist()
    assert sorted(nl["ports"]) == sorted(p.name for p in c.ports)
    assert len(nl["ports"]) == 4


@pytest.mark.parametrize("add_via", [True, False])
def test_bump_pad_links_ports_into_netlist(add_via: bool) -> None:
    c = gf.components.bump_pad(add_via=add_via)
    nl = c.get_netlist()
    assert sorted(nl["ports"]) == ["e1", "e2", "e3", "e4"]
    assert len(nl["nets"]) == 0


@pytest.mark.parametrize("cell_name", ["mzi_lattice", "mzi_lattice_mmi"])
def test_mzi_lattice_links_all_four_ports(cell_name: str) -> None:
    c = getattr(gf.components, cell_name)()
    nl = c.get_netlist()
    assert sorted(nl["ports"]) == ["o1", "o2", "o3", "o4"]
    assert len(nl["nets"]) == 0


def test_spiral_racetrack_heater_doped_no_bogus_nets_and_all_ports_linked() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        c = gf.components.spiral_racetrack_heater_doped()
    stale = [w for w in caught if "connected then moved" in str(w.message)]
    assert stale == []
    nl = c.get_netlist()
    assert sorted(nl["ports"]) == ["bot_e1", "bot_e2", "o1", "o2", "top_e1", "top_e2"]
    assert len(nl["nets"]) == 0
