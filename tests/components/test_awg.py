"""Tests for the AWG length_increment feature."""

from __future__ import annotations

import numpy as np
import pytest
from gdsfactory.components.filters.awg import awg


def test_awg_default_builds() -> None:
    c = awg()
    names = [p.name for p in c.ports]
    assert "o1" in names
    assert "arm_lengths" not in c.info  # default keeps original behavior


def test_awg_constant_length_increment() -> None:
    """Each arm is exactly length_increment longer than the previous one."""
    dl = 50
    c = awg(arms=8, length_increment=dl)
    lengths = np.asarray(c.info["arm_lengths"])
    assert np.allclose(np.diff(lengths), dl, atol=1e-3), lengths


def test_awg_arms_with_a_length_increment_do_not_touch() -> None:
    c = awg(arms=8, length_increment=50)
    drawn = c.get_polygons(layers=[(1, 0)], merge=False)[(1, 0)]
    merged = c.get_polygons(layers=[(1, 0)], merge=True)[(1, 0)]
    # Arms that lie on top of each other lose their overlap in the merge.
    assert _area(merged) == pytest.approx(_area(drawn), rel=1e-6)


def _area(polygons: list[list[tuple[float, float]]]) -> float:
    total = 0.0
    for points in polygons:
        x, y = np.asarray(points).T
        total += abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    return total
