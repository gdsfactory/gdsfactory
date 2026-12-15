"""shapes.rounded_rectangle: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import linspace
from gdsfactory.component_functions.layers import get_layer

__all__ = ["rounded_rectangle"]


def rounded_rectangle(
    width: float = 20.0,
    height: float = 10.0,
    corner_radius_x: float = 3.0,
    corner_radius_y: float | None = 0.0,
    n_corner_points: int = 20,
    layer: gt.LayerSpec = "WG",
    port_type: str | None = None,
) -> gf.Component:
    """Returns a rectangle with rounded corners, centered at origin.

    Args:
        width: total width of the rectangle.
        height: total height of the rectangle.
        corner_radius_x: x-radius of the corner arcs.
        corner_radius_y: y-radius of the corner arcs. Defaults to corner_radius_x.
        n_corner_points: number of points per corner arc.
        layer: layer spec.
        port_type: None, optical, or electrical.

    Notes:
        A rectangle centred on the origin with elliptical corners
        (`corner_radius_y` 0 means the same as `corner_radius_x`).
    """
    corner_radius_y = corner_radius_y or corner_radius_x
    rx = min(corner_radius_x, width / 2)
    ry = min(corner_radius_y, height / 2)
    hw, hh = width / 2, height / 2
    corners = [
        (hw - rx, hh - ry, 0, math.pi / 2),
        (-hw + rx, hh - ry, math.pi / 2, math.pi),
        (-hw + rx, -hh + ry, math.pi, 3 * math.pi / 2),
        (hw - rx, -hh + ry, 3 * math.pi / 2, 2 * math.pi),
    ]
    points = []
    for cx, cy, start, end in corners:
        for t in linspace(start, end, n_corner_points):
            points.append((cx + rx * math.cos(t), cy + ry * math.sin(t)))
    c = gf.Component("rounded_rectangle")
    lay = get_layer(layer)
    c.add_polygon(points, lay)
    if port_type:
        prefix = "o" if port_type == "optical" else "e"
        for index, (x, y, angle, port_width) in enumerate(
            (
                (hw, 0, 0, height - 2 * ry),
                (-hw, 0, 180, height - 2 * ry),
                (0, hh, 90, width - 2 * rx),
                (0, -hh, 270, width - 2 * rx),
            )
        ):
            c.add_port(
                f"{prefix}{index + 1}",
                x,
                y,
                angle,
                gf.rect(lay, port_width),
                port_type=port_type,
            )
        names = [f"{prefix}{index + 1}" for index in range(4)]
        from gdsfactory.component_functions._geometry import auto_rename_ports

        auto_rename_ports(
            c,
            names if port_type == "optical" else [],
            names if port_type != "optical" else [],
        )
        if port_type == "electrical":
            c.add_pin("pad", [f"e{index + 1}" for index in range(4)])
    return c
