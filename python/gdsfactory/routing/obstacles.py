"""Obstacles: the geometry a router may need, kept out of the routers.

A router plans from **ports** — where each port is and which way it points — and
never from polygons. A route that must go *around* something needs geometry, and
that is a different question with a different answer:

- the geometry is the **placed cells'**: a bend's real bounding box or polygons,
  not the leg its ports reserve, so a cell that draws past its ports or off its
  own centreline blocks exactly what it draws;
- it is an **input to a search**, not part of the plan, so the routers that place
  bends and straights (`route_single`, `route_bundle`) import none of this.

This module is where a geometry-aware router (`route_astar`) gets that input.
It knows nothing about bends, routes or ports: it turns a component into
obstacle boxes and a discretization grid, and the caller decides what to do with
them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from typing import Sequence

    from gdsfactory import _gdsf
    from gdsfactory.typings import LayerSpec

__all__ = ["obstacle_boxes", "routing_grid"]

BBox = tuple[float, float, float, float]
"""An axis-aligned obstacle box `(x0, y0, x1, y1)` in microns."""


def obstacle_boxes(
    component: _gdsf.Component,
    avoid_layers: Sequence[LayerSpec] | None = None,
) -> list[BBox]:
    """Axis-aligned obstacle boxes `(x0, y0, x1, y1)` in `component`.

    With no `avoid_layers`, every placed instance blocks its own bounding box —
    the whole of what that cell draws, whatever its ports say. With
    `avoid_layers`, only the polygons on those layers block, taken from the
    flattened component, so a shape that is smaller (or larger) than its cell's
    box blocks what it actually draws.

    Args:
        component: the component to read the obstacles from.
        avoid_layers: layers to read as obstacles, or `None` for every instance
            bounding box.
    """
    from gdsfactory.pdk import get_layer_tuple

    boxes: list[BBox] = []
    if avoid_layers is None:
        for reference in component.insts.values():
            (x0, y0), (x1, y1) = reference.bbox
            boxes.append((float(x0), float(y0), float(x1), float(y1)))
    else:
        layers = [get_layer_tuple(layer) for layer in avoid_layers]
        flat = component.copy_anonymous()
        flat.flatten()
        for layer in layers:
            for polygon in flat.polygon_contours(layer):
                points = np.asarray(polygon.exterior, dtype=float)
                boxes.append(
                    (
                        float(points[:, 0].min()),
                        float(points[:, 1].min()),
                        float(points[:, 0].max()),
                        float(points[:, 1].max()),
                    )
                )
    return boxes


def routing_grid(
    component: _gdsf.Component,
    resolution: float = 0.5,
    avoid_layers: Sequence[LayerSpec] | None = None,
    distance: float = 1,
    *,
    bounds: tuple[float, float, float, float] | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """A discretization grid over `component` with obstacle cells set.

    The grid covers the component's bounding box (widened to `bounds` when
    given) with a fixed `resolution` step, and every cell within `distance` of an
    obstacle from `obstacle_boxes` is marked blocked, so no grid edge can jump
    across one.

    Args:
        component: the component to read the obstacles from.
        resolution: grid step in um.
        avoid_layers: layers to read as obstacles, or `None` for every instance
            bounding box.
        distance: clearance kept around each obstacle, in um.
        bounds: optional `(x0, y0, x1, y1)` the grid must also cover.

    Returns:
        `(grid, x, y)`: the blocked mask over the `(x, y)` cell coordinates.
    """
    xmin = ymin = float("inf")
    xmax = ymax = float("-inf")
    if component.bbox is not None:
        (x0, y0), (x1, y1) = component.bbox
        if np.isfinite([x0, y0, x1, y1]).all():
            xmin, ymin, xmax, ymax = float(x0), float(y0), float(x1), float(y1)
    if bounds is not None:
        bx0, by0, bx1, by1 = bounds
        xmin = min(xmin, float(bx0))
        ymin = min(ymin, float(by0))
        xmax = max(xmax, float(bx1))
        ymax = max(ymax, float(by1))
    if not np.isfinite([xmin, ymin, xmax, ymax]).all():
        xmin = ymin = xmax = ymax = 0.0

    margin = max(float(distance) + 2.0 * float(resolution), 2.0 * float(resolution))
    x0_grid = xmin - margin
    y0_grid = ymin - margin
    nx = max(int(np.ceil((xmax + margin - x0_grid) / resolution)) + 1, 2)
    ny = max(int(np.ceil((ymax + margin - y0_grid) / resolution)) + 1, 2)
    a = x0_grid + np.arange(nx, dtype=np.float64) * resolution
    b = y0_grid + np.arange(ny, dtype=np.float64) * resolution
    grid = np.zeros((len(a), len(b)), dtype=np.float64)

    for bx0, by0, bx1, by1 in obstacle_boxes(component, avoid_layers):
        ix = (a + resolution > bx0 - distance) & (a < bx1 + distance)
        iy = (b + resolution > by0 - distance) & (b < by1 + distance)
        if not ix.any():
            ix[int(np.abs((a + resolution / 2.0) - (bx0 + bx1) / 2.0).argmin())] = True
        if not iy.any():
            iy[int(np.abs((b + resolution / 2.0) - (by0 + by1) / 2.0).argmin())] = True
        grid[np.ix_(ix, iy)] = 1.0

    return np.round(grid, 3), np.round(a, 3), np.round(b, 3)
