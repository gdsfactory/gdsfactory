"""quantum._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from typing import Any

import gdsfactory as gf
import gdsfactory.typings as gt


def _place(
    c: gf.Component,
    size_x: float,
    size_y: float,
    layer: "gt.LayerSpec",
    x: float,
    y: float,
    *,
    rectangle: Any,
) -> Any:
    """A `rectangle` with its lower-left corner moved to `(x, y)`."""
    return (c << gf.get_cell(rectangle)(size=(size_x, size_y), layer=layer)).move(
        (x, y)
    )
