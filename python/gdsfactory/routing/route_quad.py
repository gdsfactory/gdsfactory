"""`route_quad`: a quadrilateral polygon between two ports.

Ported from gdsfactory9's `route_quad` (phidl's): the four port-edge corners,
sorted by angle about their centroid to a convex polygon, added on `layer`. A
polygon, not a bends-and-straights route.

"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from gdsfactory import _gdsf
from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import LayerSpec, Port


__all__ = ["route_quad"]


def _center(port: _gdsf.Port) -> tuple[float, float]:
    center = getattr(port, "center", None)
    if center is not None:
        return (float(center[0]), float(center[1]))
    return (float(port.x), float(port.y))


def _port_width(port: _gdsf.Port, override: float | None) -> float:
    if override is not None:
        return float(override)
    width = getattr(port, "width", None)
    if width:
        return float(width)
    cross_section = getattr(port, "cross_section", None)
    if isinstance(cross_section, dict):
        params = cross_section.get("params", {})
        if "width" in params:
            return float(params["width"])
    raise ValueError("route_quad needs a width1/width2, or a port carrying a width")


def _edges(
    port: _gdsf.Port, width: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    """The two corners across the port's face, `width` apart (a port's edge)."""
    theta = math.radians(float(port.angle))
    across = (-math.sin(theta), math.cos(theta))
    x, y = _center(port)
    half = width / 2
    return (x + across[0] * half, y + across[1] * half), (
        x - across[0] * half,
        y - across[1] * half,
    )


@mirrors(
    "gdsfactory.routing.route_quad",
    removed={
        "manhattan_target_step": "gdsfactory9's has no effect: both of its branches add the same four-vertex polygon",
    },
)
def route_quad(
    component: Component,
    port1: Port,
    port2: Port,
    width1: float | None = None,
    width2: float | None = None,
    layer: LayerSpec = (1, 0),
) -> None:
    """Legacy · gdsfactory9. Draw a quadrilateral between two ports.

    For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

    `layer` is a resolved `(layer, datatype)` pair. Widths default to the ports'
    cross-section widths.

    Args:
        component: Component to add the route to.
        port1: Port to start route. port2 : Port objects to end route.
        port2: End port.
        width1: Width of quadrilateral at ports. If None, uses port widths.
        width2: Width of quadrilateral at ports. If None, uses port widths.
        layer: Layer to put the route on.

    gdsfactory9 Args:
        manhattan_target_step: [removed] gdsfactory9's has no effect: both of its branches add the same four-vertex polygon.

    Returns:
        None.

    Example:
        ```gdsf
        # Legacy · gdsfactory9
        import gdsfactory as gf

        c = gf.Component()
        p1 = c << gf.components.pad()
        p2 = c << gf.components.pad()
        p2.move((200, 120))
        gf.routing.route_quad(c, p1.ports["e3"], p2.ports["e1"], layer=(49, 0))
        c.plot()
        ```
    """
    vertices = list(_edges(port1, _port_width(port1, width1))) + list(
        _edges(port2, _port_width(port2, width2))
    )
    cx = sum(v[0] for v in vertices) / 4
    cy = sum(v[1] for v in vertices) / 4
    vertices.sort(key=lambda v: math.atan2(v[0] - cx, v[1] - cy))
    dbu = _gdsf.dbu()
    grid = [(round(x / dbu), round(y / dbu)) for x, y in vertices]
    twice_area = sum(
        x0 * y1 - y0 * x1 for (x0, y0), (x1, y1) in zip(grid, [*grid[1:], grid[0]])
    )
    # Coincident or collinear ports collapse the quad to a line; skip it.
    if twice_area:
        component.add_polygon(vertices, layer)
    component.record_route_connect(port1, port2)
