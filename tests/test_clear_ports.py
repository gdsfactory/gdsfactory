"""`clear_ports` takes a cleared port's links with it."""

from __future__ import annotations

import pathlib

import gdsfactory as gf
import pytest


@pytest.fixture(autouse=True)
def _fresh_store(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store"))


def _linked() -> tuple[gf.Component, gf.Instance]:
    c = gf.Component("clear_ports_top")
    r = c.add_ref(gf.components.straight(length=10), name="S")
    c.add_port("o1", port=r["o1"])
    c.add_port("o2", port=r["o2"])
    return c, r


def test_swapped_names_follow_their_ports() -> None:
    c, r = _linked()
    c.clear_ports()
    c.add_port("o1", port=r["o2"])
    c.add_port("o2", port=r["o1"])
    assert c.get_netlist()["ports"] == {"o1": "S,o2", "o2": "S,o1"}


def test_a_port_re_added_elsewhere_has_no_link() -> None:
    c, _ = _linked()
    c.clear_ports()
    c.add_port("o1", center=(100, 100), orientation=0, cross_section="strip")
    netlist = c.get_netlist()
    assert netlist["ports"].get("o1") != "S,o1"
    assert all({net["p1"], net["p2"]} != {"o1", "S,o1"} for net in netlist["nets"])


def test_a_restored_port_keeps_its_link() -> None:
    c, _ = _linked()
    previous = list(c.ports)
    c.clear_ports()
    for port in previous:
        c.add_port(port.name, port=port)
    assert c.get_netlist()["ports"]["o1"] == "S,o1"


def test_a_renamed_port_keeps_its_link() -> None:
    c, _ = _linked()
    previous = list(c.ports)
    c.clear_ports()
    c.add_port("in", port=previous[0])
    assert c.get_netlist()["ports"]["in"] == "S,o1"


def test_a_route_keeps_the_links_of_the_ports_it_restores() -> None:
    c = gf.Component("clear_ports_route")
    p1 = c.add_ref(gf.components.pad(), name="P1")
    p2 = c.add_ref(gf.components.pad(), name="P2")
    p2.move((200, 150))
    c.add_port("in", port=p1["e3"])
    gf.routing.route_single_electrical(c, p1["e3"], p2["e1"], width=10, layer=(49, 0))
    assert c.get_netlist()["ports"]["in"] == "P1,e3"
