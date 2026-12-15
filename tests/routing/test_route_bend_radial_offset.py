"""Routes with offset circular bends (bend_circular radial_offset)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import partial

import kfactory as kf
import pytest

import gdsfactory as gf
from gdsfactory.gpdk import PDK

WG = (1, 0)
OFFSET = 0.05


@pytest.fixture
def restore_pdk() -> Iterator[None]:
    gf.clear_cache()
    try:
        yield
    finally:
        gf.clear_cache()
        PDK.activate(force=True)


def _region(c: gf.Component) -> kf.kdb.Region:
    return kf.kdb.Region(c.begin_shapes_rec(c.kcl.layer(*WG))).merged()


def _min_space(c: gf.Component) -> int:
    pairs = _region(c).isolated_check(10_000, False, kf.kdb.Metrics.Projection)
    return min(pair.distance() for pair in pairs.each())


def _steps(r: kf.kdb.Region) -> int:
    """Edges as long as the offset: the steps at the ends of offset bends."""
    step = round(OFFSET * 1000)
    return sum(1 for e in r.edges().each() if abs(e.length() - step) <= 2)


def _bend(radial_offset: float) -> Callable[..., gf.Component]:
    return partial(gf.components.bend_circular, radial_offset=radial_offset)


def _l_route(radial_offset: float) -> gf.Component:
    c = gf.Component()
    s1 = c << gf.components.straight()
    s2 = c << gf.components.straight()
    s2.rotate(90)
    s2.move((100, 100))
    gf.routing.route_single(
        c,
        s1.ports["o2"],
        s2.ports["o1"],
        bend=_bend(radial_offset),
        cross_section="strip",
    )
    return c


def _z_route(radial_offset: float) -> gf.Component:
    c = gf.Component()
    s1 = c << gf.components.straight()
    s2 = c << gf.components.straight()
    s2.move((100, 50))
    gf.routing.route_single(
        c,
        s1.ports["o2"],
        s2.ports["o1"],
        bend=_bend(radial_offset),
        cross_section="strip",
    )
    return c


def _u_route(radial_offset: float) -> gf.Component:
    c = gf.Component()
    s1 = c << gf.components.straight()
    s2 = c << gf.components.straight()
    s2.rotate(180)
    s2.move((0, 60))
    gf.routing.route_single(
        c,
        s1.ports["o2"],
        s2.ports["o2"],
        bend=_bend(radial_offset),
        cross_section="strip",
    )
    return c


def _z_bundle(radial_offset: float, separation: float = 3.0) -> gf.Component:
    """Z bundle: the router places the middle segments at the separation."""
    c = gf.Component()
    for i in range(4):
        a = c << gf.components.straight(length=10)
        a.move((0, 20 * i))
        b = c << gf.components.straight(length=10)
        b.move((300, 150 + 20 * i))
        c.add_port(f"a{i}", port=a.ports["o2"])
        c.add_port(f"b{i}", port=b.ports["o1"])
    gf.routing.route_bundle(
        c,
        [c.ports[f"a{i}"] for i in range(4)],
        [c.ports[f"b{i}"] for i in range(4)],
        bend=_bend(radial_offset),
        cross_section="strip",
        separation=separation,
    )
    return c


ROUTES = {"L": (_l_route, 1), "Z": (_z_route, 2), "U": (_u_route, 4)}


@pytest.mark.parametrize("name", ROUTES)
def test_route_single(name: str) -> None:
    build, n_bends = ROUTES[name]
    ref, offset = _region(build(0)), _region(build(OFFSET))
    assert ref.count() == offset.count() == 1
    assert not (ref ^ offset).is_empty()
    # a step on both edges at each end of every bend
    assert _steps(ref) == 0
    assert _steps(offset) == 4 * n_bends


def test_route_bundle_connected() -> None:
    assert _region(_z_bundle(OFFSET)).count() == 4


def test_route_bundle_keeps_drawn_separation() -> None:
    assert _min_space(_z_bundle(OFFSET)) == _min_space(_z_bundle(0))


def test_route_bundle_all_angle_has_no_cracks() -> None:
    """Steps at off-grid faces must not leave a crack between bend and straight."""

    def build(radial_offset: float) -> gf.Component:
        c = gf.Component()
        for i in range(3):
            a = c << gf.components.straight(length=10)
            a.move((0, 10 * i))
            b = c << gf.components.straight(length=10)
            b.dmove((150, 60 + 10 * i))
            b.rotate(30)
            c.add_port(f"a{i}", port=a.ports["o2"])
            c.add_port(f"b{i}", port=b.ports["o1"])
        gf.routing.route_bundle_all_angle(
            c,
            [c.ports[f"a{i}"] for i in range(3)],
            [c.ports[f"b{i}"] for i in range(3)],
            bend=partial(
                gf.components.bend_circular_all_angle, radial_offset=radial_offset
            ),
            cross_section="strip",
        )
        c.insert_vinsts()
        return c

    ref, offset = _region(build(0)), _region(build(OFFSET))
    assert ref.count() == offset.count() == 3
    assert offset.isolated_check(5).is_empty()


def test_routes_use_pdk_default(restore_pdk: None) -> None:
    gf.clear_cache()
    PDK.model_copy(
        update={"name": "radial_offsets", "bend_radial_offsets": {"strip": OFFSET}}
    ).activate(force=True)
    c = gf.Component()
    s1 = c << gf.components.straight()
    s2 = c << gf.components.straight()
    s2.rotate(90)
    s2.move((100, 100))
    route = gf.routing.route_single(
        c, s1.ports["o2"], s2.ports["o1"], bend="bend_circular", cross_section="strip"
    )
    bends = [i.cell for i in route.instances if "bend" in i.cell.name]
    assert bends and all(b.info["radial_offset"] == OFFSET for b in bends)
    assert _steps(_region(c)) == 4

    c = gf.Component()
    w1 = c << gf.components.straight(length=20)
    w2 = c << gf.components.straight(length=20)
    w2.move((150, 60))
    w2.rotate(30)
    gf.routing.route_dubins(
        c, port1=w1.ports["o2"], port2=w2.ports["o1"], cross_section="strip", radius=20
    )
    bends = [i.cell for i in c.vinsts if "bend" in i.cell.name]
    assert bends and all(b.info["radial_offset"] == OFFSET for b in bends)
