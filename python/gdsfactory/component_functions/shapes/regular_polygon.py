"""shapes.regular_polygon: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["hexagon", "octagon", "regular_polygon"]


def regular_polygon(
    sides: int = 6,
    side_length: float = 10.0,
    port_width: float | None = 0.0,
    layer: gt.LayerSpec = "WG",
    port_type: str | None = "placement",
) -> gf.Component:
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
    c = gf.Component("regular_polygon")
    lay = get_layer(layer)
    step = 2 * math.pi / sides
    radius = side_length / (2 * math.sin(math.pi / sides))
    rotation = math.pi / 2 - step / 2
    points = [
        (radius * math.cos(i * step + rotation), radius * math.sin(i * step + rotation))
        for i in range(sides)
    ]
    c.add_polygon(points, lay)
    apothem = side_length / (2 * math.tan(math.pi / sides))
    profile = gf.rect(lay, port_width or side_length)
    for side in range(sides):
        angle = 270 + side * 360 / sides
        x, y = (
            apothem * math.cos(math.radians(angle)),
            apothem * math.sin(math.radians(angle)),
        )
        c.add_port(f"o{side + 1}", x, y, angle % 360, profile, port_type=port_type)
    return c


def hexagon(
    side_length: float = 10.0,
    port_width: float = 0.0,
    layer: gt.LayerSpec = "WG",
    *,
    regular_polygon: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A `regular_polygon` of six sides.

    Args:
        side_length: of the edges.
        port_width: the width of port of the polygon (in electrical pads, the port width may not equal to the side length).
        layer: Specific layer to put polygon geometry on.
    """
    c = gf.Component("hexagon")
    c.add_ports(
        (
            c
            << gf.get_cell(regular_polygon)(
                sides=6, side_length=side_length, port_width=port_width, layer=layer
            )
        ).ports
    )
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def octagon(
    side_length: float = 10.0,
    port_width: float = 0.0,
    layer: gt.LayerSpec = "WG",
    *,
    regular_polygon: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A `regular_polygon` of eight sides.

    Args:
        side_length: of the edges.
        port_width: the width of port of the polygon (in electrical pads, the port width may not equal to the side length).
        layer: Specific layer to put polygon geometry on.
    """
    c = gf.Component("octagon")
    c.add_ports(
        (
            c
            << gf.get_cell(regular_polygon)(
                sides=8, side_length=side_length, port_width=port_width, layer=layer
            )
        ).ports
    )
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
