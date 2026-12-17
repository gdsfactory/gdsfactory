"""Inset ports must terminate on their own band's end faces."""

import gdsfactory as gf
import pytest

WG = (70, 1)
RAIL = (71, 1)


def _stack() -> gf.CrossSection:
    return gf.CrossSection(
        "stack",
        [(RAIL, 1, 3), (WG, -0.5, 0.5)],
        core_bands=[1],
        domain="optical",
    )


def test_constant_band_can_be_cut_beside_a_taper() -> None:
    xs = gf.CrossSection("rail", [(WG, -0.5, 0.5), (RAIL, 1, 3)], domain="optical")
    c = gf.path.straight(10, npoints=3).extrude(
        xs,
        width_function=lambda t: 1 + t,
        insets={1: (1, 2)},
        ports={0: ("in", "out"), 1: ("a", "b")},
    )
    assert c.area(layer=WG) == 15
    assert c.area(layer=RAIL) == 14
    assert c["a"].center == (1, -2)
    assert c["b"].center == (8, -2)
    assert c["out"].width == 2


def test_each_band_stops_at_its_own_ports() -> None:
    c = gf.Component()
    gf.extrude(
        c,
        _stack(),
        [(0, 0), (10, 0)],
        extra_ports={0: ("a", "b")},
        insets={1: (1, 2), 0: (3, 4)},
    )
    assert c.area(layer=WG) == 7
    assert c.area(layer=RAIL) == 6
    assert c["o1"].center == (1, 0)
    assert c["o2"].center == (8, 0)
    assert c["a"].center == (3, -2)
    assert c["b"].center == (6, -2)


@pytest.mark.parametrize("start", [10, 11])
def test_inset_at_or_past_a_corner_uses_the_surviving_segment(start: int) -> None:
    c = gf.Component()
    gf.extrude(
        c,
        _stack(),
        [(0, 0), (10, 0), (10, 10)],
        extra_ports={0: ("a", "b")},
        insets={0: (start, 2)},
    )
    assert c.area(layer=RAIL) == 2 * (18 - start)
    assert c["a"].center == (12, start - 10)
    assert c["a"].orientation == 270
    assert c["b"].center == (12, 8)
    assert c["o1"].center == (0, 0)
    assert c["o1"].orientation == 180


def test_negative_inset_extends_the_end_segment() -> None:
    c = gf.path.straight(length=10).extrude("strip", insets={0: (-1, -2)})
    assert c["o1"].x == -1
    assert c["o2"].x == 12
    assert c.dxsize == 13


@pytest.mark.parametrize("band", [1, 4])
def test_invalid_inset_is_rejected_before_drawing(band: int) -> None:
    c = gf.Component()
    with pytest.raises(ValueError, match="inset"):
        gf.extrude(c, _stack(), [(0, 0), (10, 0)], insets={band: (8, 2)})
    assert not c.ports
    assert not c.layers


def test_inset_does_not_silently_drop_sampled_widths() -> None:
    with pytest.raises(ValueError, match="inset"):
        gf.path.straight(length=10).extrude(
            "strip", width_function=lambda t: 0.5 + t, insets={0: (1, 2)}
        )
