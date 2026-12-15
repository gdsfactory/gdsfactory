"""quantum._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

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
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Instance:
    """A `rectangle` with its lower-left corner moved to `(x, y)`."""
    return (c << gf.get_cell(rectangle)(size=(size_x, size_y), layer=layer)).move(
        (x, y)
    )
