from __future__ import annotations

import gdsfactory as gf
from gdsfactory.gpdk import LAYER
from gdsfactory.symbols import floorplan_with_block_letters


def test_symbol_text_is_on_the_text_layer() -> None:
    component = gf.components.straight(length=10, width=0.5)
    symbol = floorplan_with_block_letters(
        component, text_layer=LAYER.M3, bbox_layer=LAYER.DEVREC
    )
    assert set(symbol.get_polygons()) == {LAYER.WG, LAYER.DEVREC, LAYER.M3}
