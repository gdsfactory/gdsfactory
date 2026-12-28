"""Reading some layers of a hierarchy gives what reading all of them gives."""

import gdsfactory as gf
import pytest

LAYERS = [(1, 0), (2, 0), (3, 0)]


@pytest.fixture
def nested() -> gf.Component:
    leaf = gf.Component()
    leaf.add_polygon([(0, 0), (9, 0), (9, 4), (3, 7)], layer=(1, 0))
    leaf.add_polygon([(2, 2), (12, 2), (12, 5), (2, 5)], layer=(1, 0))
    leaf << gf.c.ring(radius=6, width=1, layer=(2, 0))
    top = gf.Component()
    row = top.add_ref(leaf, columns=3, rows=2, column_pitch=30, row_pitch=40)
    row.rotate(33)
    (top << leaf).mirror_x()
    top.add_polygon([(0, 0), (10, 0), (10, 3)], layer=(3, 0))
    return top


@pytest.mark.parametrize("merge", [False, True])
def test_polygons_of_one_layer_are_those_of_a_full_read(
    nested: gf.Component, merge: bool
) -> None:
    every = nested.get_polygons(merge=merge, by="tuple")
    points = nested.get_polygons_points(merge=merge, by="tuple")
    for layer in LAYERS:
        assert nested.get_polygons(merge=merge, by="tuple", layers=[layer]) == {
            layer: every[layer]
        }
        one = nested.get_polygons_points(merge=merge, by="tuple", layers=[layer])
        assert repr(one[layer]) == repr(points[layer])


def test_boxes_areas_and_copies_of_one_layer(nested: gf.Component) -> None:
    areas = [nested.area(layer) for layer in LAYERS]
    assert sum(areas) == pytest.approx(nested.area())
    for layer, area in zip(LAYERS, areas, strict=True):
        only = nested.extract([layer])
        assert only.area() == pytest.approx(area)
        assert only.dbbox()._bf() == nested.dbbox(layer)._bf()


def test_a_layer_nothing_draws_on(nested: gf.Component) -> None:
    assert nested.dbbox((9, 9))._bf() == ((0, 0), (0, 0))
    assert nested.area((9, 9)) == 0
    assert nested.get_polygons(layers=[(9, 9)]) == {}
