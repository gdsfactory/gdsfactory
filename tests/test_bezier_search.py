from collections.abc import Callable

import numpy as np
import pytest
from gdsfactory.component_functions import _geometry, _numerics
from gdsfactory.component_functions.bends._helpers import (
    find_min_curv_bezier_control_points,
)


@pytest.mark.parametrize("npoints", [3, 4, 101, 201])
def test_bezier_angle_penalty(monkeypatch: pytest.MonkeyPatch, npoints: int) -> None:
    start, end = (1.3, -2.7), (40.0, 20.0)
    vertex = np.array([3.1, 4.7, 12.9, -9.1])
    path = np.asarray(_geometry.bezier([start, (3.1, 4.7), (12.9, -9.1), end], npoints))
    angles = _numerics.angles_deg(path)
    curvature = _numerics.curvature(path, np.linspace(0, 1, npoints))
    max_curv = np.abs(curvature).max()
    expected = (abs(angles[0] - 45.0) + abs(angles[-2])) * 0.08 + max_curv

    def sample_once(
        func: Callable[[np.ndarray], float], _x0: list[float]
    ) -> tuple[np.ndarray, float]:
        value = func(vertex)
        assert value == expected
        return vertex, value

    monkeypatch.setattr(_numerics, "nelder_mead", sample_once)
    find_min_curv_bezier_control_points(start, end, 45.0, 0.0, npoints, alpha=0.08)
