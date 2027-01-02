"""Electrical clearances, reusable profiles and branch-line connectivity."""

from collections import Counter
from collections.abc import Callable
from functools import partial

import gdsfactory as gf
import pytest
from gdsfactory.component_functions import xsections


@pytest.mark.parametrize("gap", [0, -1, 0.0001])
@pytest.mark.parametrize(
    "factory",
    [
        gf.c.coplanar_waveguide,
        gf.c.cpw_via_transition,
        partial(gf.c.cpw_t_loaded, teeth=0),
    ],
    ids=["coplanar_waveguide", "cpw_via_transition", "cpw_t_loaded_unloaded"],
)
def test_cpw_requires_clearance(
    factory: Callable[..., gf.Component], gap: float
) -> None:
    with pytest.raises(ValueError, match="gap"):
        factory(gap=gap)


def test_cpw_t_loaded_checks_clearance_only_between_present_teeth() -> None:
    with pytest.raises(ValueError, match="Opposing T shapes"):
        gf.c.cpw_t_loaded(gap=16)
    c = gf.c.cpw_t_loaded(teeth=0, gap=gf.kcl.dbu)
    assert len(c.polygon_contours("M3")) == 3


def test_coplanar_waveguide_signal_ports_and_bend() -> None:
    metal = (81, 2)
    xs = xsections.cpw_with_grounds(signal_width=6, ground_width=12, gap=4, layer=metal)
    assert xs.bands() == [(metal, -3, 3), (metal, 7, 19), (metal, -19, -7)]
    c = gf.c.coplanar_waveguide(
        length=80,
        signal_width=6,
        ground_width=12,
        gap=4,
        layer=metal,
        port_names=("west", "east"),
    )
    assert [(p.name, p.center, p.orientation) for p in c.ports] == [
        ("west", (-40, 0), 180),
        ("east", (40, 0), 0),
    ]
    for p in c.ports:
        assert p.cross_section.bands() == xs.bands()
        assert (p.layer, p.width, p.port_type) == (metal, 6, "electrical")
    bend = gf.path.extrude(gf.path.arc(radius=100, angle=90), xs)
    assert len(bend.polygon_contours(metal)) == 3


def test_microstrip_straight_extends_ground_past_signal_ports() -> None:
    signal, ground = (81, 1), (82, 1)
    c = gf.c.microstrip_straight(
        length=60, width=8, ground_margin=3, signal_layer=signal, ground_layer=ground
    )
    assert c.dbbox_bounds(signal) == ((0, -4), (60, 4))
    assert c.dbbox_bounds(ground) == ((-3, -7), (63, 7))
    assert [(p.name, p.center, p.orientation) for p in c.ports] == [
        ("e1", (0, 0), 180),
        ("e2", (60, 0), 0),
    ]
    for p in c.ports:
        assert p.cross_section.bands() == [(signal, -4, 4), (ground, -7, 7)]
        assert (p.layer, p.width, p.port_type) == (signal, 8, "electrical")


def test_zero_length_rf_lines_keep_both_signal_ports() -> None:
    microstrip = gf.c.microstrip_straight(length=0)
    assert microstrip.dbbox_bounds("M1") == ((-20, -27), (20, 27))
    for c in (microstrip, gf.c.coplanar_waveguide(length=0)):
        assert c["e1"].center == c["e2"].center == (0, 0)
        assert (c["e1"].orientation, c["e2"].orientation) == (180, 0)


def test_branch_line_coupler_netlist() -> None:
    c = gf.c.branch_line_coupler(
        width=6,
        width_coupled=9,
        quarter_wave_length=90,
        connection_length=15,
        signal_layer="M2",
        ground_layer="M3",
    )
    assert [(p.name, p.center, p.orientation) for p in c.ports] == [
        ("e1", (-15, -3), 180),
        ("e2", (111, -3), 0),
        ("e3", (111, -90), 0),
        ("e4", (-15, -90), 180),
    ]
    assert len(c.polygon_contours("M3")) == 1
    assert not c.stale_circuit_nets()
    nl = c.get_netlist()
    instances = nl["instances"]
    assert Counter(i["component"].split(".")[-1] for i in instances.values()) == {
        "microstrip_straight": 8,
        "_branch_line_junction": 4,
    }
    assert set(nl["ports"]) == {"e1", "e2", "e3", "e4"}
    assert len(nl["nets"]) == 12
    assert len(gf.read.from_yaml(nl).get_netlist()["nets"]) == 12
    # Every internal port is paired once, and the four remaining ends are exposed.
    ports = {f"{ref.name},{p.name}": p for ref in c.insts for p in ref.ports}
    for name, endpoint in nl["ports"].items():
        assert ports.pop(endpoint).center == c[name].center
    for net in nl["nets"]:
        a, b = ports.pop(net["p1"]), ports.pop(net["p2"])
        assert a.center == b.center
        assert (a.orientation - b.orientation) % 360 == 180
        assert a.width == b.width
        assert a.port_type == b.port_type == "electrical"
        assert a.layer == b.layer == gf.get_layer("M2")
    assert not ports


def test_branch_line_coupler_zero_feed_exposes_junctions() -> None:
    nl = gf.c.branch_line_coupler(connection_length=0).get_netlist()
    assert len(nl["ports"]) == 4
    assert all(port.endswith(",feed") for port in nl["ports"].values())
