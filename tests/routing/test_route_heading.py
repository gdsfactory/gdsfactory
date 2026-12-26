"""An optical route leaves its ports the way they face, or raises."""

import gdsfactory as gf
import pytest
from gdsfactory.typings import CrossSectionSpec

ROUTERS = ["route_single", "route_bundle"]
HEADING = "but the port faces"


def _ports(
    c: gf.Component, cross_section: CrossSectionSpec = "strip"
) -> tuple[gf.Port, gf.Port]:
    a = c << gf.c.straight(length=20, cross_section=cross_section)
    b = c << gf.c.straight(length=20, cross_section=cross_section)
    b.move((60, 40))
    return a.ports["o2"], b.ports["o1"]


def _route(
    router: str,
    steps: list[dict[str, float]],
    cross_section: CrossSectionSpec = "strip",
) -> int:
    c = gf.Component()
    start, end = _ports(c, cross_section)
    before = len(list(c.insts))
    try:
        getattr(gf.routing, router)(
            c, start, end, cross_section=cross_section, steps=steps
        )
    except ValueError:
        assert len(list(c.insts)) == before
        raise
    return len(list(c.insts)) - before


def _route_waypoints(
    router: str,
    waypoints: list[tuple[float, float]],
    **kwargs: object,
) -> int:
    c = gf.Component()
    start, end = _ports(c)
    before = len(list(c.insts))
    try:
        getattr(gf.routing, router)(
            c, start, end, cross_section="strip", waypoints=waypoints, **kwargs
        )
    except ValueError:
        assert len(list(c.insts)) == before
        raise
    return len(list(c.insts)) - before


@pytest.mark.parametrize("router", ROUTERS)
@pytest.mark.parametrize("first", [{"dx": -20}, {"dy": 20}, {"dy": -20}])
def test_optical_route_against_its_port_raises(
    router: str, first: dict[str, float]
) -> None:
    second = {"dy": 40.0} if "dx" in first else {"dx": 20.0}
    with pytest.raises(ValueError, match="but the port faces 0 degrees"):
        _route(router, [first, second], "strip")


@pytest.mark.parametrize("router", ROUTERS)
def test_optical_route_leaving_at_an_acute_angle_raises(router: str) -> None:
    waypoints = [(20.0, 0.0), (30.0, 10.0), (60.0, 40.0)]
    with pytest.raises(ValueError, match=HEADING):
        _route_waypoints(router, waypoints)


@pytest.mark.parametrize("router", ROUTERS)
def test_optical_route_against_the_end_port_raises(router: str) -> None:
    waypoints = [(20.0, 0.0), (60.0, 0.0), (60.0, 40.0)]
    with pytest.raises(ValueError, match="faces 180 degrees"):
        _route_waypoints(router, waypoints)


@pytest.mark.parametrize("router", ROUTERS)
def test_optical_route_along_its_port_is_placed(router: str) -> None:
    assert _route(router, [{"dx": 20}, {"dy": 40}], "strip") > 0


def test_heading_tolerance_wraps_at_zero() -> None:
    # 0.001 radians is about 0.0573 degrees. Both start angles face nearly east.
    xs = gf.get_cross_section("strip")
    end = gf.Port(center=(50, 0), orientation=180, cross_section=xs)
    c = gf.Component()

    def route(angle: float) -> None:
        start = gf.Port(center=(0, 0), orientation=angle, cross_section=xs)
        gf.routing.route_single(
            c, start, end, cross_section=xs, waypoints=[(0.0, 0.0), (50.0, 0.0)]
        )

    with pytest.raises(ValueError, match=HEADING):
        route(359.94)
    assert not list(c.insts)
    route(359.95)
    assert len(list(c.insts)) == 1


def test_reversed_waypoints_still_place() -> None:
    waypoints = [(60.0, 40.0), (40.0, 40.0), (40.0, 0.0), (20.0, 0.0)]
    assert _route_waypoints("route_single", waypoints) > 0


def test_start_angles_only_skips_the_start_check() -> None:
    c = gf.Component()
    start, end = _ports(c)
    waypoints = [(20.0, 0.0), (60.0, 0.0), (60.0, 40.0)]
    with pytest.raises(ValueError, match="faces 180 degrees"):
        gf.routing.route_bundle(
            c,
            [start],
            [end],
            cross_section="strip",
            waypoints=waypoints,
            start_angles=0.0,
        )


def test_end_angles_only_skips_the_end_check() -> None:
    c = gf.Component()
    start, end = _ports(c)
    waypoints = [(20.0, 0.0), (20.0, 40.0), (60.0, 40.0)]
    with pytest.raises(ValueError, match="faces 0 degrees"):
        gf.routing.route_bundle(
            c,
            [start],
            [end],
            cross_section="strip",
            waypoints=waypoints,
            end_angles=180.0,
        )


def test_unspecified_domain_profile_is_checked() -> None:
    cross_section = gf.CrossSection("custom", [((1, 0), -0.25, 0.25)])
    with pytest.raises(ValueError, match=HEADING):
        _route("route_single", [{"dy": 20}, {"dx": 20}], cross_section)


def test_electrical_bundle_can_leave_sideways() -> None:
    assert _route("route_bundle", [{"dy": 20}, {"dx": 20}], "metal_routing") > 0


def test_fiber_steps_against_the_port_raise() -> None:
    with pytest.raises(ValueError, match="but the port faces"):
        gf.routing.add_fiber_single(
            gf.c.straight(length=20), steps=[{"dy": 20}, {"dx": 30}]
        )
