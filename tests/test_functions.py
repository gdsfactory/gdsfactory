import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.gpdk import LAYER


def test_get_polygons() -> None:
    c = gf.c.rectangle(size=(10, 10), centered=True)

    p = c.get_polygons(layers=("WG",), by="tuple")
    key = next(iter(p.keys()))

    assert key == (1, 0)

    p = c.get_polygons(layers=("WG",), by="index")
    key = next(iter(p.keys()))
    assert key == LAYER.WG

    p = c.get_polygons(layers=("WG",), by="name")
    key = next(iter(p.keys()))
    assert key == "WG"


def test_get_point_inside() -> None:
    c = gf.c.rectangle(size=(10, 4), centered=False)
    point = gf.functions.get_point_inside(c, "WG")
    np.testing.assert_array_equal(point, [5.0, 2.0], strict=True)


def test_get_point_inside_placed_geometry() -> None:
    parent = gf.Component()
    parent.add_rectangle("WG", 0, 0, 1, 1)
    parent.add_rectangle((2, 0), 0, 0, 100, 100)
    ref = parent.add_ref_off_grid(
        gf.c.rectangle(size=(10, 4), centered=False), x=20.0002, y=3.0003, angle=90
    )

    for obj in (ref, parent):
        point = gf.functions.get_point_inside(obj, (1, 0))
        np.testing.assert_allclose(point, [18.0002, 8.0003])
    assert len(parent.insts) == 1


def test_get_point_inside_nested_path() -> None:
    child = gf.Component()
    child.add_path("WG", width=2, points=[(0, 0), (10, 0)])
    child.add_rectangle((2, 0), 0, 0, 100, 100)
    middle = gf.Component()
    middle.add_ref_off_grid(child, x=3, y=2, angle=90)
    parent = gf.Component()
    ref = parent.add_ref_off_grid(middle, x=10, y=5, reflection=True)
    parent.add_rectangle("WG", 20, 20, 30, 30)

    # An instance read excludes the parent's own shapes, even on the same layer.
    np.testing.assert_allclose(gf.functions.get_point_inside(ref, "WG"), [13, -2])
    np.testing.assert_allclose(gf.functions.get_point_inside(parent, "WG"), [25, 25])


def test_get_point_inside_avoids_hole() -> None:
    c = gf.Component()
    c.add_polygon(
        [(0, 0), (10, 0), (10, 10), (0, 10)],
        layer="WG",
        holes=[[(2, 2), (2, 8), (8, 8), (8, 2)]],
    )
    x, y = gf.functions.get_point_inside(c, "WG")
    assert 0 < x < 10 and 0 < y < 10
    assert not (2 <= x <= 8 and 2 <= y <= 8)


def test_get_point_inside_sub_dbu_crossing() -> None:
    c = gf.Component()
    c.add_polygon([(0, 0), (0.001, 0.001), (0.002, 0.003)], layer="WG")
    # At y = 1 DBU the left edge crosses at 2/3 DBU. Rounding closes the gap.
    x, y = gf.functions.get_point_inside(c, "WG") * 1000
    np.testing.assert_allclose([x, y], [11 / 9, 5 / 3])


def test_get_point_inside_fractional_self_intersection() -> None:
    c = gf.Component()
    c.add_polygon([(0, 0), (0.004, 0.005), (0, 0.005), (0.002, 0)], layer="WG")
    # The crossing at (4/3, 5/3) DBU is the apex of the larger, upper triangle.
    point = gf.functions.get_point_inside(c, "WG") * 1000
    np.testing.assert_allclose(point, [16 / 9, 35 / 9])


@pytest.mark.parametrize(
    "points",
    [
        [(0, 0), (8, 8), (0, 8), (8, 0)],
        [(0, 0), (2, 2), (2, 0), (0, 2)],
        [(0, 0), (5, 0), (5, 5), (0, 5)] * 2,
    ],
)
def test_get_point_inside_nonzero_fill(points: list[tuple[int, int]]) -> None:
    from shapely import Point, Polygon

    c = gf.Component()
    c.add_polygon(points, layer="WG")
    # Allow for roundoff when comparing a point on a diagonal with the edge.
    point = Point(gf.functions.get_point_inside(c, "WG")).buffer(1e-9)
    assert any(
        Polygon(p.exterior, p.holes).contains(point)
        for p in gf.merge(c).polygon_contours("WG")
    )


def test_get_point_inside_largest_first() -> None:
    c = gf.Component()
    c.add_rectangle("WG", 0, 0, 10, 4)
    c.add_rectangle("WG", 15, 0, 16, 1)
    np.testing.assert_allclose(gf.functions.get_point_inside(c, "WG"), [5, 2])


def test_get_point_inside_empty_layer() -> None:
    with pytest.raises(ValueError, match="No geometry found on layer"):
        gf.functions.get_point_inside(gf.c.rectangle(), (999, 0))


@pytest.mark.parametrize("angle", [1, 31])
def test_get_point_inside_rotated_line(angle: int) -> None:
    line = gf.Component()
    line.add_polygon([(0, 0), (1, 0), (2, 0)], layer="WG")
    parent = gf.Component()
    parent.add_ref_off_grid(line, x=4.0002, y=8.0003, angle=angle)
    with pytest.raises(ValueError, match="No geometry found on layer"):
        gf.functions.get_point_inside(parent, "WG")


def test_trim() -> None:
    layer = (1, 0)
    c1 = gf.c.rectangle(size=(11, 11), centered=True, layer=layer).dup()
    c2 = gf.functions.trim(
        c1,
        domain=((-5, -5), (-5, +5), (+5, +5), (+5, -5)),
    )
    area = c2.area(layer=layer)
    assert area == 100, f"{area} != 100"
    assert len(c2.ports) == len(c1.ports), f"{len(c2.ports)} != {len(c1.ports)}"


def test_trim_no_clipping() -> None:
    layer = (1, 0)
    c1 = gf.c.rectangle(size=(10, 10), centered=True, layer=layer).dup()
    c2 = gf.functions.trim(
        c1,
        domain=((-5, -5), (-5, +5), (+5, +5), (+5, -5)),
    )
    assert c1.area(layer=layer) == c2.area(layer=layer), (
        f"{c1.area(layer=layer)} != {c2.area(layer=layer)}"
    )

    assert len(c2.ports) == len(c1.ports), f"{len(c2.ports)} != {len(c1.ports)}"


def test_area() -> None:
    c = gf.Component()
    _ = c << gf.c.rectangle(size=(10, 10), layer=(1, 0), centered=True)
    _ = c << gf.c.rectangle(size=(10, 10), layer=(1, 0), centered=True)
    area = c.area(layer=(1, 0))
    assert area == 100.0, f"{area} != 100"


def test_extract() -> None:
    c = gf.Component()
    r1 = c << gf.c.compass(size=(10, 10), layer=(1, 0))
    r2 = c << gf.c.compass(size=(10, 10), layer=(2, 0))
    r2.xmin = r1.xmax

    c1 = c.extract(layers=[(1, 0)])
    c2 = c.extract(layers=["WG"])
    area1 = c1.area(layer=(1, 0))
    area2 = c2.area(layer=(1, 0))

    area3 = c1.area(layer=(2, 0))
    assert area1 == 100.0, f"{area1} != 100"
    assert area2 == 100.0, f"{area2} != 100"
    assert area3 == 0.0, f"{area3} != 0"
