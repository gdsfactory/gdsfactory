"""The modern planner surface works on port pairs, not cell recipes."""

from __future__ import annotations

import warnings

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory._materializers import UnplacedError
from gdsfactory.routing import _manhattan


def port(x: float, y: float, angle: float) -> gf.Port:
    return gf.Port(center=(x, y), orientation=angle, cross_section=gf.rect((1, 0), 0.5))


@pytest.mark.parametrize(
    ("name", "end", "options"),
    [
        ("spine", (100, 50, 270), {"waypoints": [(30, 0), (30, 50)]}),
        ("straight", (100, 0, 180), {}),
        ("L", (100, 50, 270), {}),
        ("J", (50, 50, 90), {"length1": 30, "length2": 40}),
        ("U", (0, 50, 0), {"length1": 50}),
        ("C", (0, 50, 180), {"length1": 20, "left1": 30, "length2": 20}),
        ("V", (100, 100, 270), {}),
        ("Z", (100, 50, 0), {"length1": 30, "length2": 50}),
        ("loopback", (0, 50, 0), {}),
        ("manhattan_shape", (100, 50, 180), {}),
        ("manhattan", (100, 50, 180), {}),
        ("dubins", (100, 50, 180), {"radius": 5}),
    ],
)
def test_batch_planners_keep_ports(
    name: str, end: tuple[int, int, int], options: dict
) -> None:
    planner = getattr(gf.plan, name)
    pairs = [(port(0, 0, 0), port(*end)) for _ in range(2)]
    assert planner([], **options) == []
    for result, (a, b) in zip(
        planner(pairs, properties={"bend": 5}, **options), pairs, strict=True
    ):
        assert isinstance(result, gf.Spine), result
        assert result.start is a and result.end is b
        np.testing.assert_allclose(
            result.points[[0, -1]], [a.center, b.center], atol=1e-9
        )


def test_plan_without_building_and_retry_only_failure() -> None:
    @gf.materializer(bend=(gf.expr("r"), gf.expr("r + lead")))
    def recipe(
        c: gf.Component, spines: list[gf.Spine], r: float = 10.0, lead: float = 3.0
    ) -> None:
        raise AssertionError("planning does not execute placement")

    a, b, bad = port(20, 0, 0), port(120, 23, 180), port(120, 100, 225)
    failed, path = gf.plan.manhattan([(a, bad), (a, b)], properties=recipe.properties)
    assert isinstance(failed, gf.ErrorSpine) and failed.start is a and failed.end is bad
    assert isinstance(path, gf.Spine) and len(path.points) == 4 and path.length == 123
    c = gf.Component()
    with pytest.raises(UnplacedError, match="pair 0"):
        recipe(c, [failed, path])
    (retry,) = gf.plan.dubins(
        [(failed.start, failed.end)],
        properties={"bend_model": {"type": "circular", "radius": 5}},
    )
    assert isinstance(retry, gf.Spine) and retry.start is a and retry.end is bad
    assert not c.get_polygons_points() and not list(c.insts)


def test_no_implicit_radius_and_one_warning_per_operation() -> None:
    pairs = [(port(0, 0, 0), port(100, 23, 180))] * 3
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        paths = gf.plan.manhattan(pairs, properties={"radius": 15, "custom": "bend"})
    for value in ([10], [10, False], "10", None):
        with pytest.warns(UserWarning, match="bend") as caught:
            result = gf.plan.manhattan(pairs, properties={"bend": value})
        assert len(caught) == 1
        for path, fallback in zip(paths, result, strict=True):
            assert isinstance(path, gf.Spine) and isinstance(fallback, gf.Spine)
            np.testing.assert_array_equal(path.points, fallback.points)
    with pytest.raises(ValueError, match="bend_model"):
        gf.plan.dubins(pairs, properties={"bend": 10})
    with pytest.raises(ValueError, match="bend"):
        gf.plan.manhattan([], properties={"bend": [-1, 2]})
    with pytest.raises(ValueError, match="start_straight"):
        gf.plan.manhattan(pairs, start_straight=-1)


def test_do_not_mask_bugs(monkeypatch: pytest.MonkeyPatch) -> None:
    def bug(*args: object) -> None:
        raise ValueError("solver bug")

    monkeypatch.setattr(_manhattan, "plan_points", bug)
    with pytest.raises(ValueError, match="solver bug"):
        gf.plan.manhattan([(port(0, 0, 0), port(50, 50, 180))])


def test_astar_disconnected_grid_and_valid_pair_share_a_batch() -> None:
    grid = np.zeros((32, 32), dtype=bool)
    grid[16, :] = True
    left = port(1.5, 3.5, 0)
    near, far = port(12.5, 3.5, 180), port(30.5, 3.5, 180)
    failed, good = gf.plan.astar([(left, far), (left, near)], blocked_grid=grid)
    assert (
        isinstance(failed, gf.ErrorSpine) and failed.start is left and failed.end is far
    )
    assert isinstance(good, gf.Spine) and good.start is left and good.end is near
    assert good.length == 11
    grid[1, 3] = True
    (blocked,) = gf.plan.astar([(left, near)], blocked_grid=grid)
    assert isinstance(blocked, gf.ErrorSpine)
    with pytest.raises(ValueError, match="grid"):
        gf.plan.astar([], blocked_grid=grid, x=np.arange(1.0))


def test_astar_explicit_nodes_and_axes() -> None:
    pair = (port(0, 0, 0), port(20, 15, 180))
    (path,) = gf.plan.astar(
        [pair],
        properties={"bend": 2},
        blocked_grid=np.zeros((36, 26), bool),
        x=np.arange(-5.0, 31),
        y=np.arange(-5.0, 21),
        start_node=(10, 5),
        end_node=(25, 20),
    )
    assert isinstance(path, gf.Spine) and path.length == 35
