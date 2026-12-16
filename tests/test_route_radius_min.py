"""A route checks its cross-section's `radius_min` against the bends it places.

gdsfactory10#1055: the routers built a sample bend at the factory's default radius
(10 um) for their port-type check, so a valid route on a profile with a larger
`radius_min` was refused, and the bends a route placed were never checked, so a
route tighter than the profile allows was drawn. The check runs
in the router, outside the bend's body, so a cached bend cannot skip it.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import gdsfactory as gf
import gdsfactory.typings as gt
import pytest


def _route(
    router: Callable[..., object],
    xs: gf.cross_section.CrossSectionSpec,
    radius: float | None,
    bend: gt.ComponentSpecOrComponent | None = None,
) -> gf.Component:
    c = gf.Component()
    a = c << gf.c.straight(length=5, cross_section=xs)
    b = c << gf.c.straight(length=5, cross_section=xs)
    b.move((300, 200))
    if router == "route_single":
        gf.routing.route_single(
            c, a.ports["o2"], b.ports["o1"], cross_section=xs, radius=radius, bend=bend
        )
    else:
        gf.routing.route_bundle(
            c,
            [a.ports["o2"]],
            [b.ports["o1"]],
            cross_section=xs,
            radius=radius,
            bend=bend,
        )
    return c


@pytest.mark.parametrize("router", ["route_single", "route_bundle"])
@pytest.mark.parametrize("minimum,expected", [(3.5, 10), (50, 50)])
def test_router_chooses_a_legal_radius(
    router: Callable[..., object], minimum: float, expected: float
) -> None:
    xs = gf.cross_section.strip(radius_min=minimum)
    c = _route(router, xs, None)
    turns = [i.cell for i in c.insts if i.cell.name.startswith("bend")]
    assert turns
    for turn in turns:
        assert turn.settings["radius"] == expected
        assert turn.ports["o2"].center == pytest.approx((expected, expected))


@pytest.mark.parametrize("router", ["route_single", "route_bundle"])
def test_prebuilt_bend_is_not_silently_enlarged(router: Callable[..., object]) -> None:
    xs = gf.cross_section.strip(radius_min=50)
    with pytest.raises(ValueError, match="CrossSection.radius_min 50"):
        _route(router, xs, None, bend=gf.c.bend_euler(radius=15))


@pytest.mark.parametrize(
    "factory",
    [
        gf.c.bend_euler,
        gf.c.bend_euler_all_angle,
        gf.c.bend_circular,
        gf.c.bend_circular_all_angle,
    ],
)
@pytest.mark.parametrize("allow", [False, True])
def test_null_bend_radius_names_the_argument(
    factory: Callable[..., object], allow: bool
) -> None:
    with pytest.raises(ValueError, match="radius=None"):
        factory(radius=None, allow_min_radius_violation=allow)


@pytest.mark.parametrize("router", ["route_single", "route_bundle"])
def test_radius_above_a_large_radius_min_routes(router: Callable[..., object]) -> None:
    xs = gf.cross_section.strip(width=1.0, radius_min=50)
    c = _route(router, xs, 60)
    assert any("bend" in i.cell.name for i in c.insts)
    assert all("_R60" in i.cell.name for i in c.insts if i.cell.name.startswith("bend"))


@pytest.mark.parametrize("router", ["route_single", "route_bundle"])
def test_radius_below_radius_min_raises(router: Callable[..., object]) -> None:
    xs = gf.cross_section.strip()
    with pytest.raises(
        ValueError, match="min_bend_radius 2 < CrossSection.radius_min 3.5"
    ):
        _route(router, xs, 2)


@pytest.mark.parametrize("router", ["route_single", "route_bundle"])
def test_bend_allowing_the_violation_routes(router: Callable[..., object]) -> None:
    xs = gf.cross_section.strip()
    bend = functools.partial(gf.c.bend_euler, allow_min_radius_violation=True)
    c = _route(router, xs, 2, bend=bend)
    assert any("bend" in i.cell.name for i in c.insts)
