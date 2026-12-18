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


def _corner(minimum: float, y: float = 0) -> gf.Spine:
    xs = gf.cross_section.strip(radius_min=minimum)
    return gf.Spine([(0, y), (100, y), (100, y + 100)], xs, xs)


@pytest.mark.parametrize("encoded", [False, True])
def test_materializer_chooses_radius_per_spine(encoded: bool) -> None:
    import json

    from gdsfactory._materializers import bends_and_straights
    from gdsfactory._params import _param

    c = gf.Component()
    materialize = bends_and_straights
    if encoded:
        materialize = functools.partial(
            bends_and_straights,
            straight=json.dumps(_param(gf.c.straight)),
            bend=json.dumps(_param(gf.c.bend_euler)),
        )
    gf.route(c, [_corner(3.5), _corner(50, 200)], materialize)
    turns = [i.cell for i in c.insts if i.cell.function_name == "bend_euler"]
    assert [bend.settings["radius"] for bend in turns] == [10, 50]
    assert [bend.ports["o2"].center for bend in turns] == [(10, 10), (50, 50)]
    if not encoded:
        assert [bend.ports["o2"].cross_section.radius_min for bend in turns] == [
            3.5,
            50,
        ]


@pytest.mark.parametrize("router", ["single", "bundle", "override"])
def test_planning_uses_port_minimum_unless_route_profile_is_explicit(
    router: str,
) -> None:
    c = gf.Component()
    starts, ends = [], []
    for y, minimum in [(0, 3.5), (20, 50)]:
        xs = gf.cross_section.strip(radius_min=minimum)
        a = c << gf.c.straight(length=5, cross_section=xs)
        b = c << gf.c.straight(length=5, cross_section=xs)
        a.move((0, y))
        b.move((500, 300 + y))
        starts.append(a.ports["o2"])
        ends.append(b.ports["o1"])
    if router == "single":
        gf.routing.route_single(c, starts[1], ends[1])
    else:
        gf.routing.route_bundle(
            c, starts, ends, cross_section="strip" if router == "override" else None
        )
    radii = [
        i.cell.settings["radius"]
        for i in c.insts
        if i.cell.function_name == "bend_euler"
    ]
    assert radii == (
        [50, 50] if router == "single" else [10 if router == "override" else 50] * 4
    )


def test_materializer_checks_explicit_radius_before_placing_any_lane() -> None:
    import json

    from gdsfactory._materializers import bends_and_straights
    from gdsfactory._params import _param

    c = gf.Component()
    with pytest.raises(ValueError, match="CrossSection.radius_min 50"):
        bends_and_straights(
            c,
            [_corner(3.5), _corner(50, 200)],
            radius=10,
            straight=json.dumps(_param(gf.c.straight)),
            bend=json.dumps(_param(gf.c.bend_euler)),
        )
    assert not list(c.insts)


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("allow", [False, True])
def test_bend_pass_checks_each_turn_before_placing(fixed: bool, allow: bool) -> None:
    """A turn below the profile's minimum radius is never placed. The turn
    that does fit is, and the stretch around the tight one goes back."""
    from gdsfactory._materializers import place_bends, place_bends_at_corners

    c = gf.Component()
    xs = gf.cross_section.strip(radius_min=50)
    spine = gf.Spine([(0, 0), (100, 0), (100, 100), (200, 100)], xs, xs)
    left = gf.c.bend_euler(radius=50)
    right = gf.c.bend_euler(radius=10, angle=-90, allow_min_radius_violation=allow)
    if fixed:
        leftover = place_bends_at_corners(c, spine, left, right)
    else:
        leftover = place_bends(c, spine, lambda turn: left if turn > 0 else right)
    if allow:
        assert len(list(c.insts)) == 2
        return
    # One bend for the turn the pass may place; the tight turn stays inside the
    # piece handed on, so a later pass with a smaller radius can claim it.
    assert len(list(c.insts)) == 1
    assert [one.points.tolist() for one in leftover] == [
        [[0.0, 0.0], [50.0, 0.0]],
        [[100.0, 50.0], [100.0, 100.0], [200.0, 100.0]],
    ]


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
