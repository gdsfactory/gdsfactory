"""`gdsfactory.path.Path` connects with `+=` and plots, as gdsfactory's does."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest
from gdsfactory import path


def test_path_iadd_connects_in_place() -> None:
    p = path.Path()
    original = id(p)

    p += path.straight(length=5)
    p += path.arc(angle=90, radius=5)

    assert id(p) == original, "`+=` mutates the path, as gdsfactory's does"
    assert len(p.points) > 2
    assert p.end_angle == 90


def test_path_plot_draws_points_in_matplotlib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, tuple[object, ...]]] = []
    plt = types.ModuleType("matplotlib.pyplot")
    for name in ("plot", "axis", "grid", "show"):
        setattr(plt, name, lambda *args, _n=name: calls.append((_n, args)))
    matplotlib = types.ModuleType("matplotlib")
    matplotlib.pyplot = plt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "matplotlib", matplotlib)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", plt)

    p = path.topic(radius=10, angle=-90, p=0.1)
    assert p.plot() is None

    assert [name for name, _ in calls] == ["plot", "axis", "grid", "show"]
    xs, ys = calls[0][1]
    np.testing.assert_array_equal(xs, p.points[:, 0])
    np.testing.assert_array_equal(ys, p.points[:, 1])
