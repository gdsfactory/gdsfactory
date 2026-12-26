"""Planning failures that have a different legacy exception contract."""

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory._planning import NoRoute
from gdsfactory.routing import _astar, _shapes
from gdsfactory.routing.route_astar import astar_grid, nearest_open_node


def test_astar_no_open_node() -> None:
    grid = np.ones((2, 2), dtype=bool)
    with pytest.raises(NoRoute, match="No open grid node"):
        _astar.astar_grid(grid, (0, 0), (1, 1))
    with pytest.raises(RuntimeError, match="No open grid node"):
        astar_grid(grid, (0, 0), (1, 1))
    with pytest.raises(RuntimeError, match="No open grid node"):
        nearest_open_node((0, 0), grid)


def test_astar_disconnected_open_nodes() -> None:
    grid = np.eye(2, dtype=bool)
    with pytest.raises(NoRoute, match="No path between"):
        _astar.astar_grid(grid, (0, 1), (1, 0))
    with pytest.raises(ValueError, match="No path between"):
        astar_grid(grid, (0, 1), (1, 0))


def test_path_V_parallel_ports() -> None:
    xs = gf.rect((1, 0), 0.5)
    start = gf.Port(center=(0, 0), orientation=0, cross_section=xs)
    end = gf.Port(center=(10, 10), orientation=0, cross_section=xs)
    with pytest.raises(np.linalg.LinAlgError):
        gf.routing.path_V(start, end)
    with pytest.raises(NoRoute, match="no unique intersection"):
        _shapes.path_V(start, end)
    opposite = gf.Port(center=(10, 10), orientation=180, cross_section=xs)
    with pytest.raises(NoRoute, match="no unique intersection"):
        _shapes.path_V(start, opposite)
