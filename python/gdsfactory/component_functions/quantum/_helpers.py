"""quantum._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf


from gdsfactory.component_functions.shapes.rectangle import rectangle


def _place(c, size_x, size_y, layer, x, y, *, rectangle):
    """A `rectangle` with its lower-left corner moved to `(x, y)`."""
    return (c << gf.get_cell(rectangle)(size=(size_x, size_y), layer=layer)).move(
        (x, y)
    )
