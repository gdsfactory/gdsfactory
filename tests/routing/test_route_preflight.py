"""Reject malformed builtin runs before adding tapers or earlier lanes."""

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
