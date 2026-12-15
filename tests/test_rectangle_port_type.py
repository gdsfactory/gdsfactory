"""`rectangle(port_type=None)` adds no ports; the default stays electrical (gdsfactory10#1058)."""

import gdsfactory as gf


def test_rectangle_port_type_none_adds_no_ports() -> None:
    c = gf.c.rectangle(size=(4, 2), layer=(1, 0), port_type=None)
    assert list(c.ports) == []
    assert len(c.pins) == 0


def test_rectangle_default_is_electrical_with_pad_pin() -> None:
    c = gf.c.rectangle(size=(4, 2), layer=(1, 0))
    assert [p.name for p in c.ports] == ["e1", "e2", "e3", "e4"]
    assert {p.port_type for p in c.ports} == {"electrical"}
    assert len(c.pins) == 1


def test_rectangle_optical_has_no_pad_pin() -> None:
    c = gf.c.rectangle(size=(4, 2), layer=(1, 0), port_type="optical")
    assert [p.name for p in c.ports] == ["o1", "o2", "o3", "o4"]
    assert len(c.pins) == 0
