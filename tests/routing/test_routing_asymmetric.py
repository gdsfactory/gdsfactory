"""Bundle and single routing keep both conductors of an asymmetric cross section connected."""

from __future__ import annotations

import functools
from typing import Any

import gdsfactory as gf
import pytest


def _asymmetric_xs() -> gf.CrossSection:
    return gf.cross_section.cross_section(
        width=None,
        sections=(((4589, 0), -1, 1), ((4589, 0), 3, 5)),
        radius=8,
    )


def _asymmetric_pad(xs: gf.CrossSection) -> gf.Component:
    return gf.path.extrude(
        gf.path.straight(10), cross_section=xs, ports={0: ("o1", "o2", "optical")}
    )


def _assert_two_continuous_conductors(c: gf.Component, *terminals: Any) -> None:
    merged = gf.boolean(c, gf.Component(), "or", layer=(4589, 0))
    assert len(merged.get_polygons_points(by="tuple")[(4589, 0)]) == 2
    for terminal in terminals:
        # Both bands reach each pad's outer face, on the correct side of the core.
        x, y = terminal.dxmin, terminal.dymin
        for band_y in (y + 1, y + 5):
            probe = gf.Component()
            probe.add_rectangle((4589, 0), x, band_y - 0.5, x + 1, band_y + 0.5)
            assert gf.boolean(probe, c, "not", layer=(4589, 0)).area((4589, 0)) == 0


@pytest.mark.parametrize("explicit_bends", [False, True])
@pytest.mark.parametrize("dy", [-100, 100])
def test_asymmetric_bend_pair(explicit_bends: bool, dy: float) -> None:
    xs = _asymmetric_xs()
    pad = _asymmetric_pad(xs)
    c = gf.Component()
    start, end = c << pad, c << pad
    end.dmove((100, dy))
    bend = (
        (
            gf.c.bend_euler(cross_section=xs, angle=90),
            gf.c.bend_euler(cross_section=xs, angle=-90),
        )
        if explicit_bends
        else "bend_euler"
    )
    routes = gf.routing.route_bundle(
        c,
        [start.ports["o2"]],
        [end.ports["o1"]],
        cross_section=xs,
        bend=bend,
        raise_on_error=True,
    )
    assert len(routes) == 1
    assert routes[0].n_bend90 == 2
    _assert_two_continuous_conductors(c, start, end)


@pytest.mark.parametrize("explicit_bends", [False, True])
@pytest.mark.parametrize("dy", [-100, 100])
def test_asymmetric_route_single(explicit_bends: bool, dy: float) -> None:
    xs = _asymmetric_xs()
    pad = _asymmetric_pad(xs)
    c = gf.Component()
    start, end = c << pad, c << pad
    end.dmove((100, dy))
    bend = (
        (
            gf.c.bend_euler(cross_section=xs, angle=90),
            gf.c.bend_euler(cross_section=xs, angle=-90),
        )
        if explicit_bends
        else "bend_euler"
    )
    route = gf.routing.route_single(
        c,
        start.ports["o2"],
        end.ports["o1"],
        cross_section=xs,
        bend=bend,
        auto_taper=False,
    )
    assert route.n_bend90 == 2
    _assert_two_continuous_conductors(c, start, end)


@pytest.mark.parametrize("explicit_bends", [False, True])
@pytest.mark.parametrize("dy", [-100, 100])
def test_asymmetric_reverse_direction(explicit_bends: bool, dy: float) -> None:
    """Routing from `o1` (mirrored start port) to `o2` keeps both bands continuous."""
    xs = _asymmetric_xs()
    pad = _asymmetric_pad(xs)
    c = gf.Component()
    start, end = c << pad, c << pad
    end.dmove((100, dy))
    bend = (
        (
            gf.c.bend_euler(cross_section=xs, angle=90),
            gf.c.bend_euler(cross_section=xs, angle=-90),
        )
        if explicit_bends
        else "bend_euler"
    )
    routes = gf.routing.route_bundle(
        c,
        [end.ports["o1"]],
        [start.ports["o2"]],
        cross_section=xs,
        bend=bend,
    )
    assert len(routes) == 1
    assert routes[0].n_bend90 == 2
    _assert_two_continuous_conductors(c, start, end)


def test_asymmetric_bend_tuple_partials_and_custom_radius() -> None:
    xs = _asymmetric_xs()
    pad = _asymmetric_pad(xs)

    # Partial factories in a 2-tuple.
    c1 = gf.Component()
    s1, e1 = c1 << pad, c1 << pad
    e1.dmove((100, 100))
    gf.routing.route_bundle(
        c1,
        [s1.ports["o2"]],
        [e1.ports["o1"]],
        cross_section=xs,
        bend=(
            functools.partial(gf.c.bend_euler, angle=90),
            functools.partial(gf.c.bend_euler, angle=-90),
        ),
    )
    _assert_two_continuous_conductors(c1, s1, e1)

    # Pre-built bends at a non-default radius without passing `radius=`.
    c2 = gf.Component()
    s2, e2 = c2 << pad, c2 << pad
    e2.dmove((120, -100))
    gf.routing.route_bundle(
        c2,
        [s2.ports["o2"]],
        [e2.ports["o1"]],
        cross_section=xs,
        bend=(
            gf.c.bend_euler(cross_section=xs, radius=15, angle=90),
            gf.c.bend_euler(cross_section=xs, radius=15, angle=-90),
        ),
    )
    _assert_two_continuous_conductors(c2, s2, e2)
    bends = [inst for inst in c2.insts if "bend_euler" in inst.cell.name]
    assert len(bends) == 2
    assert all(inst.cell.settings["radius"] == 15.0 for inst in bends)

    # Anonymous extruded bend components in a 2-tuple.
    c3 = gf.Component()
    s3, e3 = c3 << pad, c3 << pad
    e3.dmove((100, 100))
    anon_left = gf.path.extrude(
        gf.path.euler(radius=10, angle=90, use_eff=True),
        cross_section=xs,
        ports={0: ("o1", "o2", "optical")},
    )
    anon_right = gf.path.extrude(
        gf.path.euler(radius=10, angle=-90, use_eff=True),
        cross_section=xs,
        ports={0: ("o1", "o2", "optical")},
    )
    gf.routing.route_bundle(
        c3,
        [s3.ports["o2"]],
        [e3.ports["o1"]],
        cross_section=xs,
        radius=10,
        bend=(anon_left, anon_right),
    )
    _assert_two_continuous_conductors(c3, s3, e3)


def test_bend_tuple_validation() -> None:
    c = gf.Component()
    s1 = c << gf.c.straight()
    s2 = c << gf.c.straight()
    s2.move((100, 100))

    with pytest.raises(ValueError, match="bend tuple must have 2 elements"):
        gf.routing.route_bundle(
            c, [s1.ports["o2"]], [s2.ports["o1"]], bend=("bend_euler",)
        )

    with pytest.raises(ValueError, match="0 'optical' ports"):
        gf.routing.route_bundle(
            c,
            [s1.ports["o2"]],
            [s2.ports["o1"]],
            cross_section="strip",
            bend=("wire_corner", "wire_corner"),
        )

    with pytest.raises(
        ValueError, match="min_bend_radius 2 < CrossSection.radius_min 3.5"
    ):
        gf.routing.route_bundle(
            c,
            [s1.ports["o2"]],
            [s2.ports["o1"]],
            cross_section="strip",
            radius=2,
            bend=(
                functools.partial(gf.c.bend_euler, angle=90),
                functools.partial(gf.c.bend_euler, angle=-90),
            ),
        )


def test_symmetric_route_still_mirrors_single_bend() -> None:
    """Symmetric cross-sections keep reusing one bend cell mirrored on right turns."""
    c = gf.Component()
    s1 = c << gf.c.straight(cross_section="strip")
    s2 = c << gf.c.straight(cross_section="strip")
    s2.move((100, 100))
    gf.routing.route_bundle(
        c, [s1.ports["o2"]], [s2.ports["o1"]], cross_section="strip", bend="bend_euler"
    )
    bends = [inst for inst in c.insts if "bend_euler" in inst.cell.name]
    assert len(bends) == 2
    assert len({inst.cell.name for inst in bends}) == 1
    assert sorted(inst.mirrored for inst in bends) == [False, True]
