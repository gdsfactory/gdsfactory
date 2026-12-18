"""Obstacles are geometry, and geometry is not what plans a route."""

import inspect
import types

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.routing import route_bundle, route_single
from gdsfactory.routing.obstacles import obstacle_boxes, routing_grid


@gf.cell
def corner_beyond_its_ports(radius: float = 10.0) -> gf.Component:
    """A 10 um corner that draws 1 um past each port: bbox 12 x 12."""
    c = gf.Component()
    for poly in (
        [(-5, -5), (5, -5), (5, 5), (-5, 5)],
        [(-6, -5), (-5, -5), (-5, 5), (-6, 5)],
        [(-5, 5), (5, 5), (5, 6), (-5, 6)],
    ):
        c.add_polygon(poly, layer=(1, 0))
    c.add_port("e1", center=(-5, 0), width=10, orientation=180, layer=(1, 0))
    c.add_port("e2", center=(0, 5), width=10, orientation=90, layer=(1, 0))
    return c


def test_obstacle_boxes_read_the_geometry_not_the_ports() -> None:
    """A placed cell blocks what it draws, which its ports do not describe."""
    c = gf.Component()
    c << corner_beyond_its_ports()
    (x0, y0, x1, y1) = obstacle_boxes(c)[0]
    assert (x0, y0, x1, y1) == (-6.0, -5.0, 5.0, 6.0)
    # Per layer, the same three shapes flattened.
    assert len(obstacle_boxes(c, avoid_layers=[(1, 0)])) == 3


def test_routing_grid_marks_the_obstacle() -> None:
    """The grid blocks cells within `distance` of a box and spans the component."""
    c = gf.Component()
    c << corner_beyond_its_ports()
    grid, x, y = routing_grid(c, resolution=1.0, distance=0.5)
    assert grid.shape == (len(x), len(y))
    blocked = np.argwhere(grid == 1.0)
    assert len(blocked) > 0
    bx = x[blocked[:, 0]]
    by = y[blocked[:, 1]]
    assert bx.min() <= -6.0 - 0.5 and bx.max() >= 5.0 + 0.5 - 1.0
    assert by.min() <= -5.0 - 0.5 and by.max() >= 6.0 + 0.5 - 1.0


@pytest.mark.parametrize("module", [route_single, route_bundle])
def test_routers_that_place_bends_do_not_read_obstacles(
    module: types.ModuleType,
) -> None:
    """The decoupling: placing a route never imports the obstacle view."""
    assert "obstacles" not in inspect.getsource(module)


def test_the_materializer_does_not_read_obstacles() -> None:
    import gdsfactory._routes as routes

    assert "obstacles" not in inspect.getsource(routes)
