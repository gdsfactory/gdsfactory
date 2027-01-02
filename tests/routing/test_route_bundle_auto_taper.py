"""`route_bundle(auto_taper=)` and the side routers built on it.

A port whose width differs from the route's takes a taper, and the bundle is
planned between the far ends of the tapers.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Literal

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.routing.auto_taper import add_auto_tapers
from gdsfactory.routing.route_bundle import Route

WG = (1, 0)
type Side = Literal["north", "south", "east", "west"]


def _banks(
    widths1: list[float], widths2: list[float], shift: tuple[float, float]
) -> tuple[gf.Component, list[gf.Port], list[gf.Port]]:
    """Two banks of straights that face each other, 30 um apart in y."""
    c = gf.Component()
    first, second = [], []
    for i, (width1, width2) in enumerate(zip(widths1, widths2, strict=True)):
        a = c << gf.components.straight(length=2, width=width1)
        a.move((-2, 30 * i))
        b = c << gf.components.straight(length=2, width=width2)
        b.move((shift[0], shift[1] + 30 * i))
        first.append(a.ports["o2"])
        second.append(b.ports["o1"])
    return c, first, second


def _tapers(c: gf.Component) -> list[gf.Instance]:
    return [inst for inst in c.insts if inst.cell.name.startswith("taper")]


def _area_xor(a: gf.Component, b: gf.Component) -> float:
    return gf.boolean(a, b, "xor", layer=(99, 0), layer1=WG, layer2=WG).area((99, 0))


def test_each_port_tapers_to_the_route_width() -> None:
    c, first, second = _banks([2.0, 0.5, 1.2], [0.8, 3.0, 0.5], (200, 100))
    routes = gf.routing.route_bundle(c, first, second, cross_section="strip")

    # Four of the six ports are not 0.5 um wide.
    assert len(_tapers(c)) == 4
    for route, port1, port2 in zip(routes, first, second, strict=True):
        assert route.start.width == route.end.width == 0.5
        assert route.start.x == port1.x + (0 if port1.width == 0.5 else 10)
        assert route.end.x == port2.x - (0 if port2.width == 0.5 else 10)
        assert route.instances
        assert not any(inst.cell.name.startswith("taper") for inst in route.instances)
    # Every net is one polygon, and no two of them touch.
    assert len(c.get_polygons(merge=True)[WG]) == 3


@pytest.mark.parametrize("sort_ports", [False, True])
@pytest.mark.parametrize("shift", [(200, 100), (150, -80), (-120, 200)])
def test_same_layout_as_tapers_placed_by_hand(
    shift: tuple[float, float], sort_ports: bool
) -> None:
    widths = [2.0, 0.5, 1.2], [0.8, 3.0, 0.5]
    c, first, second = _banks(*widths, shift)
    gf.routing.route_bundle(
        c, first, second, cross_section="strip", sort_ports=sort_ports
    )
    d, first, second = _banks(*widths, shift)
    gf.routing.route_bundle(
        d,
        add_auto_tapers(d, first, "strip"),
        add_auto_tapers(d, second, "strip"),
        cross_section="strip",
        sort_ports=sort_ports,
        auto_taper=False,
    )
    assert _area_xor(c, d) == 0


def test_one_pair_is_the_route_of_route_single() -> None:
    c, (first,), (second,) = _banks([2.0], [2.0], (200, 100))
    gf.routing.route_bundle(c, first, second, cross_section="strip")
    d, (first,), (second,) = _banks([2.0], [2.0], (200, 100))
    gf.routing.route_single(d, first, second, cross_section="strip")
    assert _area_xor(c, d) == 0


def test_no_tapers_without_auto_taper_or_cross_section() -> None:
    c, first, second = _banks([2.0], [2.0], (200, 100))
    (route,) = gf.routing.route_bundle(
        c, first, second, cross_section="strip", auto_taper=False
    )
    assert not _tapers(c)
    assert route.start == first[0]

    c, first, second = _banks([2.0], [2.0], (200, 100))
    gf.routing.route_bundle(c, first, second)
    assert not _tapers(c)


def test_ports_on_another_layer_are_left_alone() -> None:
    c = gf.Component()
    a = c << gf.components.straight(length=2, cross_section="nitride")
    b = c << gf.components.straight(length=2, cross_section="nitride")
    b.move((100, 50))
    gf.routing.route_bundle(c, [a.ports["o2"]], [b.ports["o1"]], cross_section="strip")
    assert not _tapers(c)


def test_route_between_different_widths_needs_the_tapers() -> None:
    c, first, second = _banks([2.0], [1.0], (200, 100))
    with pytest.raises(ValueError, match="no transition"):
        gf.routing.route_bundle(
            c, first, second, cross_section="strip", auto_taper=False
        )
    gf.routing.route_bundle(c, first, second, cross_section="strip")
    assert len(c.get_polygons(merge=True)[WG]) == 1


@pytest.mark.parametrize("gap", [5.0, 19.5])
def test_too_little_room_for_the_tapers_places_nothing(gap: float) -> None:
    c, first, second = _banks([2.0, 2.0], [2.0, 2.0], (gap, 0))
    with pytest.raises(ValueError, match=r"need 20.000 um.*auto_taper=False"):
        gf.routing.route_bundle(c, first, second, cross_section="strip")
    assert len(list(c.insts)) == 4


def test_tapers_that_meet_leave_nothing_to_route() -> None:
    c, first, second = _banks([2.0, 2.0], [2.0, 2.0], (20, 0))
    routes = gf.routing.route_bundle(c, first, second, cross_section="strip")
    assert [route.length for route in routes] == [0, 0]
    assert len(_tapers(c)) == 4
    assert len(c.get_polygons(merge=True)[WG]) == 2


def test_a_run_that_does_not_fit_leaves_no_tapers() -> None:
    @gf.cell
    def limited_straight(length: float = 10) -> gf.Component:
        return gf.components.straight(length=min(length, 50)).copy()

    c, first, second = _banks([2.0, 2.0], [2.0, 2.0], (160, 0))
    with pytest.raises(ValueError, match="straight"):
        gf.routing.route_bundle(
            c, first, second, cross_section="strip", straight=limited_straight
        )
    assert len(list(c.insts)) == 4


def test_waypoints_that_start_at_the_port_start_at_its_taper() -> None:
    c, first, second = _banks([2.0], [2.0], (100, 50))
    (route,) = gf.routing.route_bundle(
        c,
        first,
        second,
        cross_section="strip",
        waypoints=[(0, 0), (40, 0), (40, 50), (100, 50)],
    )
    corners = np.unique(route.points, axis=0).tolist()
    assert corners == [[10, 0], [40, 0], [40, 50], [90, 50]]
    assert route.length == 130


def test_waypoints_inside_a_taper_are_refused() -> None:
    c, first, second = _banks([2.0], [2.0], (100, 50))
    with pytest.raises(ValueError, match="auto_taper=False"):
        gf.routing.route_bundle(
            c,
            first,
            second,
            cross_section="strip",
            waypoints=[(5, 0), (5, 50)],
        )
    assert len(list(c.insts)) == 2


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("gap", [15.0, 20.0])
def test_waypoints_need_room_for_the_tapers(n: int, gap: float) -> None:
    c, first, second = _banks([2.0] * n, [2.0] * n, (gap, 0))
    with pytest.raises(ValueError, match="auto_taper=False"):
        gf.routing.route_bundle(
            c,
            first,
            second,
            cross_section="strip",
            waypoints=[(50, 100), (-100, 100)],
        )
    assert len(list(c.insts)) == 2 * n


@pytest.mark.parametrize("gap", [11.0, 15.0, 19.0])
@pytest.mark.parametrize("widths", [(0.2, 0.2), (0.2, 2.0), (1.0, 3.0)])
def test_tapers_side_by_side_must_not_overlap(
    widths: tuple[float, float], gap: float
) -> None:
    # Two facing tapers share a stretch of `20 - gap`, where each is wider or
    # narrower than its port.
    def overlap(offset: float) -> float:
        first, second = gf.Component(), gf.Component()
        for d, width, x, y, angle in (
            (first, widths[0], 0, 0, 0),
            (second, widths[1], gap, offset, 180),
        ):
            taper = d << gf.components.taper(width1=width, width2=0.5)
            taper.rotate(angle)
            taper.move((x, y))
        both = gf.boolean(first, second, "and", layer=WG, layer1=WG, layer2=WG)
        return both.area(WG)

    for offset in np.arange(0.05, 2, 0.05).round(3):
        c, first, second = _banks([widths[0]], [widths[1]], (gap, offset))
        if overlap(offset) > 1e-3:
            with pytest.raises(ValueError, match="auto_taper=False"):
                gf.routing.route_bundle(c, first, second, cross_section="strip")
            assert not _tapers(c)
        elif offset >= sum(widths) / 2:
            gf.routing.route_bundle(c, first, second, cross_section="strip")
            assert len(_tapers(c)) == 2


def _bends_and_straights() -> dict[str, object]:
    params = {
        "straight": json.dumps(gf._param(gf.components.straight)),
        "bend": json.dumps(gf._param(gf.components.bend_euler)),
        "radius": 10.0,
    }
    return {
        "kind": {
            "function": {
                "name": "gdsf.builtin.bends_and_straights",
                "params": json.dumps(params),
            }
        }
    }


def test_config_that_does_not_fit_leaves_no_tapers() -> None:
    # The bundle is planned for 5 um bends, and the materializer draws 10 um.
    c, first, second = _banks([2.0], [2.0], (60, 10))
    with pytest.raises(ValueError):
        gf.routing.route_bundle(
            c,
            first,
            second,
            cross_section=gf.cross_section.strip(radius_min=5),
            radius=5,
            config=_bends_and_straights(),
        )
    assert len(list(c.insts)) == 2


def test_config_routes_from_the_tapers() -> None:
    config = _bends_and_straights()
    c, first, second = _banks([2.0, 1.0], [1.0, 0.5], (200, 100))
    routes = gf.routing.route_bundle(
        c, first, second, cross_section="strip", config=config
    )
    assert len(_tapers(c)) == 3
    assert [route.start.width for route in routes] == [0.5, 0.5]
    assert len(c.get_polygons(merge=True)[WG]) == 2
    # The layout and each route's cells are those of the built-in bends and
    # straights, which leave the tapers out.
    d, first, second = _banks([2.0, 1.0], [1.0, 0.5], (200, 100))
    builtin = gf.routing.route_bundle(d, first, second, cross_section="strip")
    assert _area_xor(c, d) == 0
    assert [len(route.instances) for route in routes] == [
        len(route.instances) for route in builtin
    ]


@pytest.mark.parametrize("with_config", [False, True])
def test_netlist_links_the_tapers(with_config: bool) -> None:
    @gf.cell
    def tapered_pair(with_config: bool = with_config) -> gf.Component:
        config = _bends_and_straights() if with_config else None
        c, first, second = _banks([2.0], [1.0], (200, 100))
        gf.routing.route_bundle(c, first, second, cross_section="strip", config=config)
        return c

    c = tapered_pair()
    netlist = c.get_netlist()
    # Two straights, two tapers, two bends and two runs in one chain.
    assert len(netlist["instances"]) == 8
    assert len(netlist["nets"]) == 7


type SideRouter = Callable[
    [gf.Component, list[gf.Port], Side], tuple[list[Route], np.ndarray]
]

SIDE_ROUTERS: dict[str, SideRouter] = {
    "side": lambda c, ports, side: gf.routing.route_ports_to_side(
        c, "strip", ports=ports, side=side
    ),
    "axis": lambda c, ports, side: (
        gf.routing.route_ports_to_y(c, ports, "strip", y=side, side=side)
        if side in ("north", "south")
        else gf.routing.route_ports_to_x(c, ports, "strip", x=side, side=side)
    ),
}


@pytest.mark.parametrize("router", SIDE_ROUTERS)
@pytest.mark.parametrize("side", ["north", "south", "east", "west"])
def test_side_routers_leave_room_for_the_tapers(router: str, side: Side) -> None:
    c = gf.Component()
    ref = c << gf.components.cross(length=20, width=2, port_type="optical")
    routes, ends = SIDE_ROUTERS[router](c, list(ref.ports), side)
    assert len(_tapers(c)) == len(routes) == 4
    # The tapers all start on the cross, which joins the four routes, and no
    # route closes a loop with another one.
    (outline,) = c.get_polygons(merge=True)[WG]
    axis = 1 if side in ("north", "south") else 0
    assert np.ptp(ends[:, axis]) == 0


def test_side_router_refuses_a_side_closer_than_the_taper() -> None:
    c = gf.Component()
    ref = c << gf.components.straight(length=10, width=2)
    port = ref.ports["o2"]
    with pytest.raises(ValueError, match="auto_taper=False"):
        gf.routing.route_ports_to_x(c, [port], "strip", x=15)
    assert not _tapers(c)
