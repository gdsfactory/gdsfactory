from __future__ import annotations

import gdsfactory as gf
import pytest

layer = (1, 0)
r1 = (8, 8)
r2 = (11, 4)

angle_resolution = 2.5


@pytest.fixture
def c1() -> gf.Component:
    return gf.components.ellipse(
        radii=r1, layer=(1, 0), angle_resolution=angle_resolution
    )


@pytest.fixture
def c2() -> gf.Component:
    return gf.components.ellipse(
        radii=r2, layer=(1, 0), angle_resolution=angle_resolution
    )


def test_boolean_not(c1: gf.Component, c2: gf.Component) -> None:
    c4 = gf.boolean(c1, c2, operation="not", layer=layer)
    assert int(c4.area(layer=layer)) == 87


def test_boolean_or(c1: gf.Component, c2: gf.Component) -> None:
    c4 = gf.boolean(c1, c2, operation="or", layer=layer)
    assert int(c4.area(layer=layer)) == 225


def test_boolean_xor(c1: gf.Component, c2: gf.Component) -> None:
    c4 = gf.boolean(c1, c2, operation="xor", layer=layer)
    assert int(c4.area(layer=layer)) == 111


def test_boolean_and(c1: gf.Component, c2: gf.Component) -> None:
    c4 = gf.boolean(c1, c2, operation="and", layer=layer)
    assert int(c4.area(layer=layer)) == 113


@pytest.mark.parametrize(
    ("op", "area", "count"),
    [("or", 150, 1), ("xor", 100, 2), ("and", 50, 1), ("not", 50, 1)],
)
def test_boolean_between_different_layers(op: str, area: int, count: int) -> None:
    a, b = gf.Component(), gf.Component()
    a.add_rectangle((10, 1), 0, 0, 10, 10)
    b.add_rectangle((20, 2), 5, 0, 15, 10)
    output = (30, 3)
    c = gf.boolean(a, b, op, layer1=(10, 1), layer2=(20, 2), layer=output)
    assert c.layers == [output]
    assert c.area(layer=output) == area
    assert len(c.get_polygons(layer=output)) == count


def test_boolean_array(c1: gf.Component, c2: gf.Component) -> None:
    a = gf.Component()
    a.add_rectangle((1, 0), 0, 0, 500, 500)

    b = gf.Component()
    b.add_rectangle((2, 0), 0, 0, 100, 100)

    c = gf.Component()
    ref_a = c << a
    ref_b = c.add_ref(b, columns=3, rows=3, column_pitch=200, row_pitch=200)

    d = gf.boolean(ref_a, ref_b, "not", layer1=(1, 0), layer2=(2, 0), layer=(1, 0))

    assert d.area((1, 0)) == 500 * 500 - 90_000


@pytest.mark.parametrize("instance", [True, False])
def test_get_ref_shapes_reads_the_placed_array(instance: bool) -> None:
    import numpy as np
    from gdsfactory.boolean import get_ref_shapes

    c = gf.Component()
    ref = c.add_ref(
        gf.c.straight(length=10),
        columns=2,
        rows=2,
        column_pitch=30,
        row_pitch=20,
    )
    ref.move((5, 8))
    assert callable(gf.boolean)
    shapes = get_ref_shapes(ref if instance else c, 1)
    assert len(shapes) == 4
    assert all(isinstance(p, np.ndarray) and p.dtype == np.float64 for p in shapes)
    assert sorted(tuple(p.min(axis=0)) for p in shapes) == [
        (5, 7.75),
        (5, 27.75),
        (35, 7.75),
        (35, 27.75),
    ]
    assert len(c.insts) == 1


def test_invalid_operation() -> None:
    a = gf.Component()
    a.add_rectangle((1, 0), 0, 0, 500, 500)

    b = gf.Component()
    b.add_rectangle((2, 0), 0, 0, 100, 100)

    with pytest.raises(ValueError):
        gf.boolean(a, b, "invalid", layer=(1, 0))


def test_boolean_normalizes_overlapping_operands() -> None:
    """An operand is a region: its overlapping boundaries are its union, not an
    even-odd cancellation."""
    a = gf.Component()
    a.add_rectangle(layer, 0, 0, 10, 10)
    a.add_rectangle(layer, 5, 5, 15, 15)
    union = gf.Component()
    union.add_polygon(
        [(0, 0), (10, 0), (10, 5), (15, 5), (15, 15), (5, 15), (5, 10), (0, 10)],
        layer,
    )

    assert gf.boolean(a, union, operation="and", layer=layer).area() == pytest.approx(
        175
    )
    assert gf.boolean(a, union, operation="xor", layer=layer).area() == pytest.approx(0)
    assert gf.boolean(a, union, operation="not", layer=layer).area() == pytest.approx(0)
    assert gf.boolean(union, a, operation="not", layer=layer).area() == pytest.approx(0)
    assert gf.boolean(a, union, operation="or", layer=layer).area() == pytest.approx(
        175
    )
