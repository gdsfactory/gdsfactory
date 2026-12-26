from __future__ import annotations

from pathlib import Path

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


def test_retracing_cut_is_empty_immediately() -> None:
    a = gf.Component()
    a.add_polygon([(0.0, 0.0), (0.001, 0.0), (0.010, 0.001)], layer=layer)
    b = gf.Component()
    b.add_rectangle(layer, -0.001, -0.001, 0.002, 0.002)

    out = gf.boolean(a, b, operation="and", layer=layer)
    assert out.get_polygons(by="tuple", layer=layer) == []
    assert out.area(layer=layer) == 0


def test_narrow_diagonal_slot_round_trips_through_gds_and_oasis(
    tmp_path: Path,
) -> None:
    # A narrow diagonal slot whose snapped cut crosses an adjacent edge if left
    # unsettled, alongside an unrelated polygon that must pass through intact.
    a = gf.Component()
    a.add_polygon(
        [
            (2.340, 4.500),
            (2.555, 4.500),
            (2.555, 4.587),
            (2.448, 4.644),
            (2.340, 4.700),
        ],
        layer=layer,
    )
    a.add_polygon(
        [
            (2.555, 4.500),
            (2.700, 4.500),
            (2.700, 4.850),
            (2.340, 4.850),
            (2.340, 4.705),
            (2.555, 4.592),
        ],
        layer=layer,
    )
    unrelated = [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 0.5),
        (0.5, 0.5),
        (0.5, 1.0),
        (0.0, 1.0),
    ]
    a.add_polygon(unrelated, layer=layer)

    b = gf.Component()
    b.add_polygon(
        [(2.498, 4.618), (2.388, 4.675), (-2.071, 4.824)],
        layer=layer,
    )

    result = gf.boolean(a, b, operation="not", layer=layer)
    expected_area = result.area(layer=layer)
    assert expected_area > 0.75

    unrelated_vertices = set(unrelated)

    gds_loaded = gf.import_gds(result.write_gds(tmp_path / "slot.gds"))
    oas_loaded = gf.import_oas(result.write_oas(tmp_path / "slot.oas"))

    for component in (result, gds_loaded, oas_loaded):
        polys = component.get_polygons(by="tuple", layer=layer)
        assert len(polys) >= 2
        # Every exported/imported outline must validate as simple on re-authoring.
        checked = gf.Component()
        rings = []
        for poly in polys:
            ring = poly[:-1] if poly[0] == poly[-1] else poly
            assert len(set(ring)) == len(ring), f"non-simple outline {poly}"
            checked.add_polygon(ring, layer=layer)
            rings.append(set(ring))
        assert component.area(layer=layer) == pytest.approx(expected_area)
        assert gf.boolean(result, component, "xor", layer=layer).area(
            layer=layer
        ) == pytest.approx(0)
        # The unrelated polygon is preserved unchanged.
        assert unrelated_vertices in rings, "unrelated polygon was altered"
