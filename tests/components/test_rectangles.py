"""`rectangles` draws one rectangle on every layer it is given."""

from __future__ import annotations

import gdsfactory as gf
import pytest

LAYERS = ((1, 0), (2, 0), (3, 0), (4, 0))


@pytest.mark.parametrize("offsets", [None, (0.0, 1.0, 2.0, 3.0)])
def test_every_layer_is_drawn(offsets: tuple[float, ...] | None) -> None:
    component = gf.components.rectangles(size=(4, 2), layers=LAYERS, offsets=offsets)
    areas = {layer: component.area(layer) for layer in LAYERS}
    assert areas == pytest.approx(
        {
            layer: (4 + 2 * offset) * (2 + 2 * offset)
            for layer, offset in zip(LAYERS, offsets or (0,) * 4, strict=True)
        }
    )


def test_default_offsets_cover_every_layer() -> None:
    component = gf.components.rectangles(size=(4, 2), layers=LAYERS)
    assert len(component.get_polygons()) == len(LAYERS)


@pytest.mark.parametrize("offsets", [(), (0.0, 1.0), (0.0, 1.0, 2.0, 3.0, 4.0)])
def test_an_offset_per_layer_is_required(offsets: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="one offset per layer"):
        gf.components.rectangles(layers=LAYERS, offsets=offsets)
    with pytest.raises(ValueError, match="one offset per layer"):
        from gdsfactory.component_functions.shapes.rectangle import rectangles

        rectangles(layers=LAYERS, offsets=offsets, rectangle="rectangle")
