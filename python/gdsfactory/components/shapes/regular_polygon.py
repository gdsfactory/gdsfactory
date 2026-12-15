import math
import gdsfactory as gf
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell
def regular_polygon(
    sides=6, side_length=10.0, port_width=0.0, layer="WG", port_type="placement"
):
    """Returns a regular N-sided polygon, with ports on each edge.

    Args:
        sides: number of sides for the polygon.
        side_length: of the edges.
        port_width: the width of port of the polygon (in electrical pads, the port width may not equal to the side length).
        layer: Specific layer to put polygon geometry on.
        port_type: optical, electrical.

    Notes:
        A regular polygon with a flat bottom side, centred on the origin, with a
        placement port facing out of the middle of each side, `o1` the bottom one
        and the rest counter-clockwise (gdsfactory9 renames only optical and
        electrical ports). `port_width` 0 means `side_length`.
    """
    return cf.regular_polygon(
        sides=sides,
        side_length=side_length,
        port_width=port_width,
        layer=layer,
        port_type=port_type,
    )


@gf.cell
def hexagon(side_length=10.0, port_width=0.0, layer="WG"):
    """A `regular_polygon` of six sides.

    Args:
        side_length: of the edges.
        port_width: the width of port of the polygon (in electrical pads, the port width may not equal to the side length).
        layer: Specific layer to put polygon geometry on.
    """
    return cf.hexagon(
        side_length=side_length,
        port_width=port_width,
        layer=layer,
        regular_polygon="regular_polygon",
    )


@gf.cell
def octagon(side_length=10.0, port_width=0.0, layer="WG"):
    """A `regular_polygon` of eight sides.

    Args:
        side_length: of the edges.
        port_width: the width of port of the polygon (in electrical pads, the port width may not equal to the side length).
        layer: Specific layer to put polygon geometry on.
    """
    return cf.octagon(
        side_length=side_length,
        port_width=port_width,
        layer=layer,
        regular_polygon="regular_polygon",
    )
