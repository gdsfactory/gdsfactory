"""Reject malformed builtin runs before adding tapers or earlier lanes."""

from functools import partial

import gdsfactory as gf
import pytest


@gf.cell
def limited_straight(length: float = 10) -> gf.Component:
    return gf.c.straight(length=min(length, 100)).copy()


@gf.cell
def lone_terminal(length: float = 10) -> gf.Component:
    c = gf.Component()
    s = c << gf.c.straight(length=length)
    s.move((0, 8))
    c.add_port("o1", port=s.ports[0])
    return c


def test_one_terminal_is_not_a_portless_straight() -> None:
    c = gf.Component()
    a, b = c << gf.c.straight(), c << gf.c.straight()
    b.movex(120)
    with pytest.raises(ValueError, match="straight"):
        gf.routing.route_single(
            c, a.ports[1], b.ports[0], straight=lone_terminal, cross_section="strip"
        )
    assert len(list(c.insts)) == 2


def test_invalid_run_does_not_leave_auto_tapers() -> None:
    c = gf.Component()
    a, b = c << gf.c.straight(width=1), c << gf.c.straight(width=1)
    b.movex(160)
    with pytest.raises(ValueError, match="straight"):
        gf.routing.route_single(
            c, a.ports[1], b.ports[0], straight=limited_straight, cross_section="strip"
        )
    assert len(list(c.insts)) == 2


def test_live_partial_still_requires_keyword_bindings() -> None:
    c = gf.Component()
    a, b = c << gf.c.straight(), c << gf.c.straight()
    b.move((100, 50))
    with pytest.raises(TypeError, match="must be bound by keyword"):
        gf.routing.route_single(c, a["o2"], b["o1"], bend=partial(gf.c.bend_euler, 10))
    assert c.element_count() == 2


def test_bundle_probes_live_bend_once_per_start_domain() -> None:
    c = gf.Component()
    starts, ends = [], []
    for y, profile in enumerate(("strip", "strip", "metal_routing")):
        pad = gf.c.straight(cross_section=profile)
        a, b = c << pad, c << pad
        a.move((0, 50 * y))
        b.move((100, 50 * y))
        starts.append(a.ports[1])
        ends.append(b.ports[0])

    probes = []

    def bend(radius: float, p: float) -> gf.Component:
        probes.append((radius, p))
        return gf.c.bend_euler(radius=radius, p=p)

    live = partial(bend, p=0.4)
    with pytest.raises(ValueError, match="0 'electrical' ports"):
        gf.routing.route_bundle(c, starts, ends, bend=live, radius=15)
    assert probes == [(15, 0.4), (15, 0.4)]
    assert c.element_count() == 6

    # No corner to place: only the shared probe should call the local factory.
    probes.clear()
    routes = gf.routing.route_bundle(c, starts[:2], ends[:2], bend=live, radius=15)
    assert len(routes) == 2
    assert probes == [(15, 0.4)]


def test_invalid_second_run_does_not_leave_first_lane() -> None:
    c = gf.Component()
    left, right = [], []
    for x, y in [(80, 0), (160, 40)]:
        a, b = c << gf.c.straight(), c << gf.c.straight()
        a.movey(y)
        b.move((x, y))
        left.append(a.ports[1])
        right.append(b.ports[0])
    with pytest.raises(ValueError, match="straight"):
        gf.routing.route_bundle(
            c,
            left,
            right,
            straight=limited_straight,
            cross_section="strip",
            sort_ports=False,
        )
    assert len(list(c.insts)) == 4
