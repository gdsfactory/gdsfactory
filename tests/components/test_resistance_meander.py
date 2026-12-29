"""Tests for resistance_meander."""

import gdsfactory as gf
import pytest


def test_resistance_meander_two_different_meanders() -> None:
    """Two meanders with different settings must not clash on cell names.

    Regression test for #3042: the meander wire was built as a Component named
    "net", so building a second meander raised "Cellname net already exists in
    the layout/KCLayout".
    """
    c = gf.Component()
    meander1 = c << gf.components.resistance_meander(num_squares=1000)
    meander2 = c << gf.components.resistance_meander(num_squares=500)
    assert meander1.cell.name != meander2.cell.name


@pytest.mark.parametrize(
    ("num_squares", "width"),
    [
        # Rows of a full pad would be shorter than a square.
        (3, 1.0),
        (20, 1.0),
        (50, 1.0),
        (8, 5.0),
        # The row length is not on the grid.
        (11, 8.0),
        (50, 8.0),
        (29, 2.0),
        # The wire is wider than half the pad.
        (10, 30.0),
        (1000, 1.0),
    ],
)
def test_wire_is_connected_and_has_num_squares(num_squares: int, width: float) -> None:
    c = gf.c.resistance_meander(num_squares=num_squares, width=width, pad_layer="M1")
    (wire,) = c.get_polygons(layers=("MTOP",), merge=True).values()
    assert len(wire) == 1
    (points,) = wire
    area = abs(
        sum(
            x0 * y1 - x1 * y0
            for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1])
        )
        / 2
    )
    # Rounding moves the length of each row by up to 1 nm.
    assert area / width**2 == pytest.approx(num_squares, abs=0.05)
    # The wire touches both pads.
    pads = c.get_polygons(layers=("M1",)).popitem()[1]
    left, right = sorted(pads, key=lambda pad: min(x for x, _ in pad))
    assert min(x for x, _ in points) == pytest.approx(max(x for x, _ in left))
    assert max(x for x, _ in points) == pytest.approx(min(x for x, _ in right))


@pytest.mark.parametrize("num_squares", [0, 1, 2])
def test_too_few_squares(num_squares: int) -> None:
    with pytest.raises(ValueError, match="at least 3"):
        gf.c.resistance_meander(num_squares=num_squares)
