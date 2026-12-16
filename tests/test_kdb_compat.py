"""The simple klayout value types are a compatibility tier.

`gf.kdb` returns tuple- and list-compatible values gdsfactory10's APIs take for `Box`/`DBox`,
`Trans`/`DTrans`, `Point`/`DPoint` and `Polygon`/`DPolygon`; the engine types
still raise. Runs under `just python-test`.

"""

import gdsfactory as gf
import pytest
from gdsfactory import kdb
from gdsfactory._removed import MigrationError


def test_value_types_return_plain_values() -> None:
    assert kdb.Point(1.2, 3.6) == (1, 3)
    assert kdb.DPoint(1.2, 3.6) == (1.2, 3.6)
    assert kdb.Box(0, 1, 10, 20) == (0, 1, 10, 20)
    assert kdb.DBox(0, 1, 1.5, 2.5) == (0.0, 1.0, 1.5, 2.5)
    assert kdb.Polygon([(0, 0), (1, 1)]) == [(0, 0), (1, 1)]
    assert kdb.DPolygon([(0.5, 0.5)]) == [(0.5, 0.5)]


def test_box_units() -> None:
    c = gf.Component()
    c.add_rectangle((1, 0), kdb.Box(-500, 0, 1500, 500))
    c.add_rectangle((2, 0), kdb.DBox(-0.5, 0, 1.5, 0.5))
    c.add_rectangle((3, 0), x0=-500, y0=0, x1=1500, y1=500)
    assert c.area((1, 0)) == c.area((2, 0)) == 1
    assert c.area((3, 0)) == 1_000_000
    assert c.bbox().left == -500


def test_polygon_units_and_argument_order() -> None:
    c = gf.Component()
    coords = [(0, 0), (2000, 0), (0, 1000)]
    points = [kdb.Point(x, y) for x, y in coords]
    dpoints = [kdb.DPoint(0, 0), kdb.DPoint(2, 0), kdb.DPoint(0, 1)]
    c.add_polygon((1, 0), kdb.Polygon(coords))
    c.add_polygon((2, 0), points)
    c.add_polygon((3, 0), kdb.DPolygon(dpoints))
    c.add_polygon((4, 0), dpoints)
    c.add_polygon(kdb.Polygon(coords), layer=(5, 0))
    c.add_polygon(points=points, layer=(6, 0))
    c.add_polygon(coords, layer=(7, 0))
    for i in range(1, 7):
        assert c.area((i, 0)) == 1
    assert c.area((7, 0)) == 1_000_000


def test_mixed_point_units_rejected_before_drawing() -> None:
    c = gf.Component()
    with pytest.raises(ValueError, match="mix"):
        c.add_polygon([(0, 0), kdb.Point(2000, 0), kdb.DPoint(0, 1)], layer=(1, 0))
    assert not c.layers


@gf.cell
def _triangle(points: tuple[tuple[int, int], ...]) -> gf.Component:
    c = gf.Component()
    c.add_polygon(points, layer=(1, 0))
    return c


def test_dbu_points_cannot_hit_a_cached_micron_shape() -> None:
    coords = ((0, 0), (2000, 0), (0, 1000))
    assert _triangle(coords).area((1, 0)) == 1_000_000
    with pytest.raises(TypeError, match="inside the factory"):
        _triangle(tuple(kdb.Point(*p) for p in coords))


def test_transforms_are_the_extension_trans() -> None:
    from gdsfactory._gdsf import Trans

    assert isinstance(kdb.Trans(0, False, 5.0, 6.0), Trans)
    assert isinstance(kdb.DTrans(90, True, 1.0, 2.0), Trans)
    assert isinstance(kdb.Trans(3, 4), Trans)
    moved = kdb.DTrans(90, True, 1.0, 2.0)
    assert (moved.disp.x, moved.disp.y) == (1.0, 2.0)
    assert (moved.angle, moved.mirror) == (90.0, True)


def test_the_engine_types_still_raise() -> None:
    for name in ("Region", "Layout", "Path"):
        with pytest.raises(MigrationError):
            getattr(kdb, name)
