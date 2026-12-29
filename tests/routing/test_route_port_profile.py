"""A route that names no profile takes the one of the port it starts on."""

from collections.abc import Callable
from functools import partial

import gdsfactory as gf
import pytest

type Router = Callable[[gf.Component, gf.Port, gf.Port], object]

ROUTERS: dict[str, Router] = {
    "single": lambda c, a, b: gf.routing.route_single(c, a, b),
    "bundle": lambda c, a, b: gf.routing.route_bundle(c, [a], [b]),
    "all_angle": lambda c, a, b: gf.routing.route_bundle_all_angle(c, [a], [b]),
}


def _ends(c: gf.Component, cross_section: gf.CrossSection) -> tuple[gf.Port, gf.Port]:
    a = c.add_port("a", center=(0, 0), orientation=0, cross_section=cross_section)
    b = c.add_port("b", center=(100, 30), orientation=180, cross_section=cross_section)
    return a, b


@pytest.mark.parametrize("router", ROUTERS)
@pytest.mark.parametrize("width", [0.5, 2.0])
def test_a_route_takes_the_profile_of_its_port(router: str, width: float) -> None:
    c = gf.Component()
    ROUTERS[router](c, *_ends(c, gf.cross_section.nitride(width=width)))
    assert {port.width for inst in c.insts for port in inst.ports} == {width}
    assert c.area("WGN") > 100 * width
    assert not c.area("WG")


def test_named_cells_keep_their_own_profile() -> None:
    c = gf.Component()
    a, b = _ends(c, gf.cross_section.strip(width=2))
    gf.routing.route_single(c, a, b, bend=partial(gf.c.bend_euler, radius=20))
    assert {port.width for inst in c.insts for port in inst.ports} == {0.5}


def test_a_metal_port_gets_a_wire() -> None:
    c = gf.Component()
    left, right = c << gf.c.pad(size=(20, 20)), c << gf.c.pad(size=(20, 20))
    right.move((200, 0))
    gf.routing.route_bundle(c, [left["e3"]], [right["e1"]])
    assert not c.area("WG")
    assert c.area("MTOP") == pytest.approx(200 * 20 + 20 * 20)


def test_equal_width_all_angle_routes_keep_their_own_layers() -> None:
    c = gf.Component()
    starts, ends = [], []
    profiles = (gf.cross_section.strip(width=0.5), gf.cross_section.nitride(width=0.5))
    for i, profile in enumerate(profiles):
        starts.append(
            c.add_port(
                f"a{i}", center=(0, 20 * i), orientation=0, cross_section=profile
            )
        )
        ends.append(
            c.add_port(
                f"b{i}",
                center=(200, 20 * i + 30),
                orientation=180,
                cross_section=profile,
            )
        )

    routes = gf.routing.route_bundle_all_angle(c, starts, ends)
    for route, start in zip(routes, starts, strict=True):
        assert {p.layer for inst in route.instances for p in inst.ports} == {
            start.layer
        }
