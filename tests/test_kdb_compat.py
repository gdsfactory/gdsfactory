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


@pytest.mark.parametrize("cls", [kdb.Trans, kdb.DTrans])
@pytest.mark.parametrize("angle", range(4))
@pytest.mark.parametrize("mirror", [False, True])
def test_quarter_turns(
    cls: type[kdb.Trans] | type[kdb.DTrans], angle: int, mirror: bool
) -> None:
    # KLayout mirrors about x before rotating; translation goes last.
    x, y = (1000, -500) if cls is kdb.Trans else (1.0, -0.5)
    t = cls(angle, mirror, x, y)
    assert (t.angle, t.mirror, t.is_mirror()) == (angle, mirror, mirror)
    assert t.rot == angle + 4 * mirror
    assert (t.disp.x, t.disp.y) == (x, y)
    assert type(t.disp.x) is type(x)
    path = gf.Path([(0, 0), (2, 0), (2, 1)])
    path.transform(t)
    end = (
        [(2, -1), (1, 2), (-2, 1), (-1, -2)]
        if mirror
        else [(2, 1), (-1, 2), (-2, -1), (1, -2)]
    )
    dx, dy = end[angle]
    if cls is kdb.Trans:
        assert t * kdb.Point(2000, 1000) == (1000 + 1000 * dx, -500 + 1000 * dy)
    else:
        assert t * kdb.DPoint(2, 1) == (1 + dx, -0.5 + dy)
    assert path.points[0] == pytest.approx((1, -0.5))
    assert path.points[-1] == pytest.approx((1 + dx, -0.5 + dy))
    assert path.start_angle == angle * 90
    assert path.end_angle == (angle * 90 + (-90 if mirror else 90)) % 360


def test_transform_overloads() -> None:
    for cls in (kdb.Trans, kdb.DTrans):
        assert cls().rot == 0
        assert cls(-1).angle == 3
        assert cls(2, True).rot == 6
        assert cls(2, True).disp == (0, 0)
        assert cls(rot=5, mirrx=True, x=2, y=3).rot == 5
        assert cls(x=2, y=1).disp == (2, 1)
        assert cls(cls.R90, 2, 3).angle == 1
        assert cls(cls.M45, 2, 3).disp == (2, 3)
    # The binary selects a different overload for two ints vs two doubles.
    assert kdb.Trans(2, 1).disp == (2, 1)
    assert kdb.DTrans(2, 1).rot == 6
    assert kdb.DTrans(2.0, 1.0).disp == (2, 1)
    assert kdb.DTrans(1, 0.5).disp == (1, 0.5)
    assert kdb.Trans(1, False, 1.9, -2.9).disp == (1, -2)
    assert kdb.DTrans(1, False, 1.9, -2.9).disp == (1.9, -2.9)


def test_native_transform_still_uses_degrees_and_microns() -> None:
    c = gf.Component()
    ref = c.add_ref(gf.c.straight(), x=1, y=2, angle=90)
    path = gf.Path([(0, 0), (2, 0)]).transform(ref.dtrans)
    assert path.points[-1] == pytest.approx((1, 4))
    assert path.end_angle == 90


def test_boxes_order_their_corners() -> None:
    assert kdb.Box(3.6, 2.5, -2.5, -8.3) == (-2, -8, 3, 2)
    assert kdb.DBox(3.6, 2.5, -2.5, -8.3) == (-2.5, -8.3, 3.6, 2.5)


def test_typed_points_at_drawing_boundaries() -> None:
    for a, b in [
        (kdb.Point(1000, 2000), kdb.Point(3000, 2000)),
        (kdb.DPoint(1, 2), kdb.DPoint(3, 2)),
        ((1, 2), (3, 2)),
    ]:
        c = gf.Component()
        c.add_port("in", center=a, layer=(1, 0), width=0.5, orientation=0)
        assert c["in"].center == (1, 2)
        port = gf.Port("p", center=b, layer=(1, 0), width=0.5, orientation=0)
        assert port.center == (3, 2)
        c.add_label((1, 0), text="here", position=b)
        (label,) = c.get_labels(layer=(1, 0))
        assert (label.x, label.y) == (3, 2)
        c.add_path((2, 0), 0.5, [a, b])
        assert c.area((2, 0)) == 1
        assert gf.Path([a, b]).length() == 2
        path = gf.Path([(0, 0), (1, 0)]).move(a)
        assert path.points[0] == pytest.approx((1, 2))
        path.append([a, b])
        assert path.length() == 3
        ref = c << gf.c.straight()
        ref.move(a)
        assert ref.origin == (1, 2)
        ref.dmove(a, b)
        assert ref.origin == (3, 2)
        ref.rotate(180, center=a)
        assert ref.origin == pytest.approx((-1, 2))
        ref.center = b
        assert ref.center == pytest.approx((3, 2))


def test_point_units_in_coordinate_helpers() -> None:
    from gdsfactory.component_layout import parse_move, reflect_points, rotate_points

    p, q = kdb.Point(1000, 2000), kdb.Point(3000, 2000)
    assert parse_move(p, q) == (2, 0)
    assert rotate_points(q, 90, center=p) == pytest.approx((1, 4))
    for reflect in (reflect_points, gf.path.reflect_points):
        result = reflect([p, q], p1=kdb.Point(0, 1000), p2=kdb.Point(1000, 1000))
        assert result.tolist() == [[1, 0], [3, 0]]


def test_transform_properties_keep_unit_identity() -> None:
    t = kdb.Trans.R90
    t.rot = 7
    t.disp = (1.9, -2.9)
    assert t.angle == 3 and t.is_mirror()
    assert t.disp == (1, -2)
    assert kdb.Trans.R90.rot == 1
    with pytest.raises(TypeError, match="same units"):
        t.disp = kdb.DPoint(2, 3)
    with pytest.raises(TypeError, match="same units"):
        t.trans(kdb.DPoint(2, 3))


def test_the_engine_types_still_raise() -> None:
    for name in ("Region", "Layout", "Path"):
        with pytest.raises(MigrationError):
            getattr(kdb, name)
