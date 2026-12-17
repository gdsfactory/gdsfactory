"""A minimum width is inclusive and cannot move legal grid features."""

import gdsfactory as gf
import pytest

LAYER = (14, 2)


@pytest.mark.parametrize("minimum", [1, 2, 3, 100, 101, 1000, 1001])
def test_opening_keeps_the_minimum_and_removes_the_next_smaller_width(
    minimum: int,
) -> None:
    c = gf.Component()
    width = minimum / 1000
    c.add_rectangle(LAYER, 0, 0, 10, width)
    if minimum > 1:
        c.add_rectangle(LAYER, 0, 4, 10, 4 + width - 0.001)

    c.fix_width(LAYER, min_width=width)
    assert c.bbox == ((0, 0), (10, width))
    assert c.area(layer=LAYER) == pytest.approx(10 * width)


@pytest.mark.parametrize("bottom", [-3, 0, 3])
def test_odd_minimum_does_not_translate_a_wide_track(bottom: int) -> None:
    c = gf.Component()
    c.add_rectangle(LAYER, 0, bottom, 10, bottom + 2)
    before = c.bbox
    c.fix_width(LAYER, min_width=0.101)
    assert c.bbox == before


def test_disconnected_shapes_cannot_rescue_an_undersized_track() -> None:
    c = gf.Component()
    c.add_rectangle(LAYER, 0, -0.006, 0.002, 0.001)
    c.add_rectangle(LAYER, -0.008, 0.002, -0.006, 0.003)
    c.fix_width(LAYER, min_width=0.003)
    assert not c.layers


def test_width_is_measured_on_merged_islands_including_holes() -> None:
    c = gf.Component()
    c.add_label(text="frame", position=(3, 3), layer=LAYER)
    labels = c.labels()
    for y in (0, 5):
        for dy in (0, 0.5):
            c.add_rectangle(LAYER, 0, y + dy, 6, y + dy + 0.5)
    for x in (0, 5):
        c.add_rectangle(LAYER, x, 1, x + 1, 5)
    c.add_rectangle(LAYER, 6, 0, 8, 0.999)
    c.fix_width(LAYER, min_width=1)
    assert c.bbox == ((0, 0), (6, 6))
    assert c.area(layer=LAYER) == 20
    assert c.labels() == labels


@pytest.mark.parametrize("minimum", [-0.1, float("inf"), float("nan")])
def test_invalid_width_does_not_edit_geometry(minimum: float) -> None:
    c = gf.Component()
    c.add_rectangle(LAYER, 0, 0, 10, 1)
    with pytest.raises(ValueError, match="min_width"):
        c.fix_width(LAYER, min_width=minimum)
    assert c.area(layer=LAYER) == 10
