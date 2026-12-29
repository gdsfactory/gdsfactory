import pathlib

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.component import (
    container,
    ensure_tuple_of_tuples,
)
from gdsfactory.pdk import get_layer


def test_component_copy() -> None:
    c1 = gf.components.mzi(delta_length=10)
    c2 = c1.copy()
    assert c1.settings["delta_length"] == 10
    assert c1.info == c2.info

    assert len(c1.ports) == len(c2.ports)
    assert len(list(c1.insts)) == len(list(c2.insts)), (
        f"{len(list(c1.insts))} != {len(list(c2.insts))}"
    )


def test_component_to_dict_can_include_none_settings() -> None:
    component = gf.components.straight(width=None)

    assert "width" not in component.to_dict()["settings"]
    assert component.to_dict(exclude_none=False)["settings"]["width"] is None


def test_component_all_angle_copy() -> None:
    c1 = gf.components.straight_all_angle(length=10)
    c2 = c1.dup()
    assert c1.settings["length"] == 10
    assert c1.info == c2.info

    assert len(c1.ports) == len(c2.ports)
    assert len(list(c1.insts)) == len(list(c2.insts)), (
        f"{len(list(c1.insts))} != {len(list(c2.insts))}"
    )


def test_hierarchy() -> None:
    c = gf.c.mzi()
    assert len(c.called_cells()) == 5, len(c.called_cells())
    assert c.child_cells() == 5, c.child_cells()


def test_trim() -> None:
    layer = (1, 0)
    c1 = gf.c.rectangle(size=(9, 9), centered=True, layer=layer).copy()
    c1.flatten()
    c1_area = c1.area(layer=layer)

    c1.trim(left=-5, right=5, top=5, bottom=-5)
    assert c1_area == c1.area(layer=layer), f"{c1_area} != {c1.area(layer=layer)}"

    c2 = gf.c.rectangle(size=(9, 9), centered=True, layer=layer).copy()
    c2.flatten()
    c2_area = c2.area(layer=layer)

    c2.trim(left=-5, right=5, top=5, bottom=-5, flatten=True)
    assert c2_area == c2.area(layer=layer), f"{c2_area} != {c2.area(layer=layer)}"


def test_flat_trim_clips_labels_by_placed_origin_on_all_layers() -> None:
    tile = gf.Component()
    tile.add_rectangle((10, 0), 0, 0, 10, 10)
    tile.add_label((10, 0), 1, 1, "keep")
    tile.add_label((20, 0), 4, 4, "boundary")
    tile.add_label((20, 0), 9, 9, "outside")
    c = gf.Component()
    c.add_ref(tile, x=1, y=1)
    c.trim(0, 0, 5, 5, flatten=True)
    assert c.labels() == [("keep", 2, 2, 10, 0), ("boundary", 5, 5, 20, 0)]
    assert c.area((10, 0)) == 16
    assert c.bbox == ((1, 1), (5, 5))
    assert len(tile.labels()) == 3


def test_bounds_enlarged_and_center() -> None:
    c = gf.Component()
    c.add_rectangle((1, 0), 0, 0, 10, 8)
    bounds = c.bbox
    assert bounds.center() == (5.0, 4.0)
    assert bounds.enlarged(2) == ((-2.0, -2.0), (12.0, 10.0))
    assert bounds.enlarged(1, 3) == ((-1.0, -3.0), (11.0, 11.0))
    collapsed = bounds.enlarged(-20, -20)
    assert collapsed.empty()
    assert collapsed.center() == (0.0, 0.0)
    assert collapsed.enlarged(1) == collapsed
    with pytest.raises(TypeError):
        bounds.enlarged(1)((1, 0))


def test_trim_flattens_placements_before_clipping() -> None:
    layer = (17, 0)
    tile = gf.c.rectangle(size=(20, 8), layer=layer, port_type=None)
    c = gf.Component()
    (c << tile).move((5, 0))
    (c << tile).move((30, 0))
    c.add_rectangle((18, 0), -5, 0, 5, 2)

    c.trim(left=0, bottom=0, right=10, top=10, flatten=True)

    assert len(c.insts) == 0
    assert c.area(layer=layer) == 40
    assert c.area(layer=(18, 0)) == 10
    assert c.bbox == ((0, 0), (10, 8))
    assert tile.area(layer=layer) == 160


def test_remove_layers() -> None:
    c = gf.Component()
    c.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(1, 0))
    c.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(2, 0))

    c.remove_layers(layers=[(2, 0)])
    assert c.area((1, 0)) == 100, f"{c.area((1, 0))}"
    assert c.area((2, 0)) == 0, f"{c.area((2, 0))}"


@pytest.mark.filterwarnings("ignore::gdsfactory.GdsfDivergenceWarning")
def test_remove_layers_reaches_placed_cells_by_default() -> None:
    child = gf.Component("child")
    child.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(2, 0))
    c = gf.Component()
    c << child
    c.add_polygon([(20, 0), (20, 10), (30, 10), (30, 0)], layer=(2, 0))

    c.remove_layers([(2, 0)], recursive=False)
    assert c.area((2, 0)) == 100
    c.remove_layers([(2, 0)])
    assert c.area((2, 0)) == 0
    assert child.area((2, 0)) == 100


def test_remove_layers_recursive_multiple_layers() -> None:
    child = gf.Component()
    child.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(1, 0))
    child.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(2, 0))
    child.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(3, 0))

    c = gf.Component()
    c.add_ref(child)
    c.add_polygon([(20, 0), (20, 10), (30, 10), (30, 0)], layer=(1, 0))
    c.add_polygon([(20, 0), (20, 10), (30, 10), (30, 0)], layer=(2, 0))
    c.add_polygon([(20, 0), (20, 10), (30, 10), (30, 0)], layer=(3, 0))

    c.remove_layers(layers=[(2, 0), (3, 0)], recursive=True)

    assert c.area((1, 0)) == 200, f"{c.area((1, 0))}"
    assert c.area((2, 0)) == 0, f"{c.area((2, 0))}"
    assert c.area((3, 0)) == 0, f"{c.area((3, 0))}"
    c.delete()
    child.delete()


@gf.cell
def _two_layer_leaf() -> gf.Component:
    c = gf.Component()
    for layer in ((1, 0), (2, 0)):
        c.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=layer)
    return c


@gf.cell
def _two_layer_middle() -> gf.Component:
    inner = gf.Component("inner")
    inner << _two_layer_leaf()
    c = gf.Component()
    c << inner
    return c


@gf.cell
def _edited_in_depth(op: str) -> gf.Component:
    c = gf.Component()
    c << _two_layer_middle()
    if op == "remove":
        c.remove_layers([(2, 0)], recursive=True)
    elif op == "remap":
        c.remap_layers({(2, 0): (3, 0)}, recursive=True)
    else:
        c.copy_layers({(2, 0): (3, 0)}, recursive=True)
    return c


@pytest.mark.filterwarnings("ignore::gdsfactory.GdsfDivergenceWarning")
@pytest.mark.parametrize(
    ("op", "areas"),
    [("remove", (100, 0, 0)), ("remap", (100, 0, 100)), ("copy", (100, 100, 100))],
)
def test_a_recursive_layer_edit_reaches_nested_cells(
    tmp_path: pathlib.Path, op: str, areas: tuple[int, int, int]
) -> None:
    path = _edited_in_depth(op).write_gds(tmp_path / "edited.gds")
    written = gf.Component.read(path)
    assert tuple(written.area((layer, 0)) for layer in (1, 2, 3)) == areas
    assert _two_layer_middle().area((2, 0)) == 100


def test_a_recursive_layer_edit_refreshes_child_bounds() -> None:
    child = gf.Component("bounded_child")
    child.add_polygon([(0, 0), (10, 0), (10, 10), (0, 10)], layer=(2, 0))
    child.add_polygon([(0, 0), (2, 0), (2, 2), (0, 2)], layer=(1, 0))
    c = gf.Component()
    ref = c << child
    assert c.bbox == ((0, 0), (10, 10))
    c.remove_layers([(2, 0)], recursive=True)
    assert c.bbox == ((0, 0), (2, 2))
    assert ref.bbox == ((0, 0), (2, 2))


@pytest.mark.filterwarnings("ignore::gdsfactory.GdsfDivergenceWarning")
def test_a_recursive_layer_edit_keeps_unchanged_children() -> None:
    child = gf.Component("unchanged_child")
    child.add_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], layer=(1, 0))
    c = gf.Component()
    ref = c << child
    before = ref.cell.name
    c.remove_layers([(99, 0)], recursive=True)
    assert ref.cell.name == before
    assert c.area((1, 0)) == 1


def test_ensure_tuple_of_tuples() -> None:
    import numpy as np

    points_np = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    result_np = ensure_tuple_of_tuples(points_np)
    assert isinstance(result_np, tuple)
    assert all(isinstance(p, tuple) for p in result_np)
    assert result_np == ((1.0, 2.0), (3.0, 4.0), (5.0, 6.0))

    points_list = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    result_list = ensure_tuple_of_tuples(points_list)
    assert isinstance(result_list, tuple)
    assert all(isinstance(p, tuple) for p in result_list)
    assert result_list == ((1.0, 2.0), (3.0, 4.0), (5.0, 6.0))

    points_np_list = [np.array([1.0, 2.0]), np.array([3.0, 4.0])]
    result_np_list = ensure_tuple_of_tuples(points_np_list)
    assert isinstance(result_np_list, tuple)
    assert all(isinstance(p, tuple) for p in result_np_list)
    assert result_np_list == ((1.0, 2.0), (3.0, 4.0))

    points_tuple = ((1.0, 2.0), (3.0, 4.0))
    result_tuple = ensure_tuple_of_tuples(points_tuple)
    assert result_tuple == points_tuple


def test_component_reference_properties() -> None:
    c = gf.Component()
    straight = gf.components.straight(length=10).copy()
    ref = c << straight

    assert ref.center == ref.dcenter
    assert ref.x == ref.dx
    assert ref.y == ref.dy
    assert ref.xmin == ref.dxmin
    assert ref.xmax == ref.dxmax
    assert ref.ymin == ref.dymin
    assert ref.ymax == ref.dymax
    assert ref.xsize == ref.dxsize
    assert ref.ysize == ref.dysize
    assert ref.size_info._bf() == ref.dsize_info._bf()


def test_component_reference_setters() -> None:
    c = gf.Component()
    straight = gf.components.straight(length=10).copy()
    ref = c << straight

    ref.x = 5.0
    assert ref.dx == 5.0
    ref.y = 10.0
    assert ref.dy == 10.0


def test_component_reference_transformations() -> None:
    c = gf.Component()
    straight = gf.components.straight(length=10).copy()
    ref = c << straight

    original_pos = ref.center
    ref.move((1.0, 2.0))
    assert ref.center != original_pos

    ref.rotate(90)
    ref.mirror()


def test_component_reference_name() -> None:
    c = gf.Component()
    straight = gf.components.straight(length=10).copy()
    ref = c << straight

    ref.name = "test_instance"
    assert ref.name == "test_instance"


def test_component_reference_flatten() -> None:
    c = gf.Component()
    straight = gf.components.straight(length=10).copy()
    ref = c << straight
    ref.flatten()


def test_component_references_getitem() -> None:
    c = gf.Component()
    straight = gf.components.straight(length=10).copy()
    ref = c << straight
    ref2 = c << straight
    ref2.name = "test_ref"

    assert c.insts[0].instance == ref.instance
    assert c.insts[1].instance == ref2.instance

    assert c.insts["test_ref"].instance == ref2.instance


def test_component_references_iter() -> None:
    c = gf.Component()
    straight = gf.components.straight(length=10).copy()
    ref = c << straight
    ref2 = c << straight

    refs = list(c.insts)
    assert len(refs) == 2
    assert refs[0].instance == ref.instance
    assert refs[1].instance == ref2.instance
    assert all(isinstance(r, gf.Instance) for r in refs)


def test_component_references_delitem() -> None:
    c = gf.Component()
    straight = gf.components.straight(length=10).copy()
    c << straight

    del c.insts[0]
    assert len(c.insts) == 0


def test_component_references_follow_later_edits() -> None:
    c = gf.Component()
    straight = gf.components.straight(length=10).copy()
    refs = c.insts
    assert len(refs) == 0

    first = c.add_ref(straight, name="first")
    second = c.add_ref(straight, name="second")
    third = c.add_ref(straight, name="third")
    assert refs.keys() == ["first", "second", "third"]
    assert refs[-1] == third
    assert [refs[i] for i in range(len(refs))] == list(refs)

    del refs["first"]
    second.name = "renamed"
    assert first not in refs
    assert "second" not in refs
    assert refs[0] == refs["renamed"] == second
    assert refs[-2] == second
    assert dict(refs.items()) == {"renamed": second, "third": third}
    for missing in (2, -3):
        with pytest.raises(IndexError):
            refs[missing]
    with pytest.raises(KeyError):
        refs["first"]


def test_component_copy_child_info() -> None:
    c1 = gf.Component()
    c2 = gf.Component()
    c2.info["test_info"] = "test_value"
    c2.info["test_info2"] = "test_value2"
    c1.copy_child_info(c2)
    assert c1.info["test_info"] == "test_value"
    assert c1.info["test_info2"] == "test_value2"


def test_container() -> None:
    c = gf.Component()
    c.info["test_info"] = "test_value"

    def test_function(component: gf.Component, **kwargs: object) -> None:
        component.info["new_info"] = kwargs.get("value", "new_value")

    result = container(c, function=test_function, value="custom_value")

    assert result.info["test_info"] == "test_value"
    assert result.info["new_info"] == "custom_value"
    assert len(result.insts) == 1


def test_offset() -> None:
    c = gf.Component()
    c.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(1, 0))
    c.offset(layer=(1, 0), distance=10)

    # gdsfactory10's own offset: a rounded dilation by 10 um, so the
    # polygon set is gdsfactory10's, not gdsfactory9's KLayout region and its slivers.
    box = c.dbbox(get_layer((1, 0)))
    assert (box.left, box.bottom, box.right, box.top) == (-10, -10, 20, 20), (
        f"{(box.left, box.bottom, box.right, box.top)}"
    )


def test_over_under() -> None:
    c = gf.Component()

    c.add_polygon([(0, 0), (0, 5), (5, 5), (5, 0)], layer=(1, 0))
    c.add_polygon([(5.001, 0), (5.001, 5), (10, 5), (10, 0)], layer=(1, 0))

    c.add_polygon([(0, 0), (0, 0.0005), (0, 0.0005), (0.0005, 0)], layer=(1, 0))

    c.over_under(layer=(1, 0), distance=1)

    # gdsfactory10's own closing: the 1 nm gap welds into one shape and
    # the sub-distance triangle goes.
    assert len(c.shapes(get_layer((1, 0)))) == 1
    box = c.dbbox(get_layer((1, 0)))
    assert (box.left, box.bottom, box.right, box.top) == (0, 0, 10, 5), (
        f"{(box.left, box.bottom, box.right, box.top)}"
    )


def test_remap_layers() -> None:
    c = gf.Component()
    c.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(1, 0))
    c.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(2, 0))

    c.remap_layers({(1, 0): (3, 0)})
    assert c.area((1, 0)) == 0, f"{c.area((1, 0))}"
    assert c.area((2, 0)) == 100, f"{c.area((2, 0))}"
    assert c.area((3, 0)) == 100, f"{c.area((3, 0))}"


def test_remap_layers_recursive_multiple_layers() -> None:
    child = gf.Component()
    child.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(1, 0))
    child.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(2, 0))

    c = gf.Component()
    ref = c.add_ref(child)
    c.remap_layers({(1, 0): (3, 0), (2, 0): (4, 0)}, recursive=True)

    component_ref_cell = gf.Component(base=ref.cell.base)
    assert component_ref_cell.area((1, 0)) == 0
    assert component_ref_cell.area((2, 0)) == 0
    assert component_ref_cell.area((3, 0)) == 100
    assert component_ref_cell.area((4, 0)) == 100
    c.delete()
    child.delete()


def test_copy_layers() -> None:
    c = gf.Component()
    c.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(1, 0))

    c2 = gf.Component()
    c2.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(5, 0))
    ref = c.add_ref(c2)
    c.copy_layers({(1, 0): (3, 0), (5, 0): (6, 0)}, recursive=False)
    assert c.area((1, 0)) == 100, f"{c.area((1, 0))}"
    assert c.area((3, 0)) == 100, f"{c.area((3, 0))}"
    component_ref_cell = gf.Component(base=ref.cell.base)
    assert component_ref_cell.area((5, 0)) == 100, f"{component_ref_cell.area((5, 0))}"
    assert component_ref_cell.area((6, 0)) == 0, f"{component_ref_cell.area((6, 0))}"

    c3 = gf.Component()
    ref2 = c3.add_ref(c)
    c3.copy_layers({(1, 0): (3, 0)}, recursive=True)
    assert c3.area((1, 0)) == 100, f"{c3.area((1, 0))}"
    assert c3.area((3, 0)) == 100, f"{c3.area((3, 0))}"
    component_ref_cell = gf.Component(base=ref2.cell.base)
    # Reading this child must still reach its grandchild, not just local shapes.
    assert component_ref_cell.area((5, 0)) == 100
    assert component_ref_cell.area((1, 0)) == 100, f"{component_ref_cell.area((1, 0))}"
    # gdsfactory10 copies onto the child rather than editing it globally: this child already carried (3, 0) from the non-recursive copy
    # above, so the recursive one adds a second, exactly coincident square —
    # which `area` merges, so it still measures one square.
    assert component_ref_cell.area((3, 0)) == 100, f"{component_ref_cell.area((3, 0))}"


def test_get_labels() -> None:
    c = gf.Component()
    c.add_label(text="test1", position=(10, 20), layer="WG")
    c.add_label(text="test2", position=(30, 40), layer="WG")

    labels = c.get_labels(layer="WG", recursive=False)
    assert len(labels) == 2
    assert labels[0].string == "test1"
    assert labels[0].x == 10
    assert labels[0].y == 20
    assert labels[1].string == "test2"
    assert labels[1].x == 30
    assert labels[1].y == 40

    c2 = gf.Component()
    ref = c2 << c
    ref.move((100, 100))

    labels = c2.get_labels(layer="WG", recursive=True)
    assert len(labels) == 2
    assert labels[0].string == "test1"
    assert labels[0].x == 110
    assert labels[0].y == 120
    assert labels[1].string == "test2"
    assert labels[1].x == 130
    assert labels[1].y == 140


def test_component_all_angle_flatten() -> None:
    c = gf.ComponentAllAngle()
    c.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(1, 0))

    c2 = gf.ComponentAllAngle()
    c2.add_polygon([(0, 0), (0, 5), (5, 5), (5, 0)], layer=(2, 0))

    c3 = gf.ComponentAllAngle()
    c3 << c
    c3 << c2

    c3.flatten()

    assert len(c.get_polygons_points(layer=(1, 0))) == 1
    assert len(c2.get_polygons_points(layer=(2, 0))) == 1

    polys1 = c3.get_polygons_points(layer=(1, 0))
    polys2 = c3.get_polygons_points(layer=(2, 0))
    assert len(polys1) == 1
    assert len(polys2) == 1

    assert min(p[0] for p in polys1[0]) == 0
    assert max(p[0] for p in polys1[0]) == 10
    assert min(p[0] for p in polys2[0]) == 0
    assert max(p[0] for p in polys2[0]) == 5


def test_component_all_angle_add_polygon_get_polygon() -> None:
    c = gf.ComponentAllAngle()
    c.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(1, 0))
    c.add_polygon([(5, 5), (5, 15), (15, 15), (15, 5)], layer=(2, 0))

    polygons = c.get_polygons_points(layer=(1, 0))
    assert len(polygons) == 1
    assert (
        min(p[0] for p in polygons[0]),
        min(p[1] for p in polygons[0]),
        max(p[0] for p in polygons[0]),
        max(p[1] for p in polygons[0]),
    ) == (0, 0, 10, 10)

    polygons = c.get_polygons_points(layer=(2, 0))
    assert len(polygons) == 1
    assert (
        min(p[0] for p in polygons[0]),
        min(p[1] for p in polygons[0]),
        max(p[0] for p in polygons[0]),
        max(p[1] for p in polygons[0]),
    ) == (5, 5, 15, 15)


def test_component_all_angle_get_polygons_points() -> None:
    c = gf.ComponentAllAngle()
    c.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(1, 0))

    points = c.get_polygons_points(layer=(1, 0))
    assert len(points) == 1
    np.testing.assert_allclose(points[0], [(0, 0), (0, 10), (10, 10), (10, 0)])

    points = c.get_polygons_points(layer=(1, 0), scale=2)
    np.testing.assert_allclose(points[0], [(0, 0), (0, 20), (20, 20), (20, 0)])

    assert c.get_polygons_points(layer=(2, 0)) == []


def test_component_add_ref_raises() -> None:
    c = gf.Component()
    c2 = gf.Component()

    with pytest.raises(ValueError):
        c.add_ref(c2, rows=2, row_pitch=0)

    with pytest.raises(ValueError):
        c.add_ref(c2, columns=2, column_pitch=0)


def test_component_absorb() -> None:
    c = gf.Component()
    c2 = gf.Component()
    c2.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(1, 0))

    ref = c.add_ref(c2)

    c.absorb(ref)
    assert not list(c.insts)
    assert len(list(c.shapes(get_layer((1, 0))))) == 1


def test_layers() -> None:
    c = gf.Component()
    c.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(1, 0))
    assert c.layers == [(1, 0)]


def test_get_netlist_recursive() -> None:
    c = gf.Component()
    child = gf.Component()
    c << child
    assert c.name in c.get_netlist(recursive=True, netlist_namer=lambda x: x.name)


def test_fix_min_width() -> None:
    c = gf.Component()
    c.add_polygon([(-8, -6), (6, 8), (7, 17), (9, 5)], layer=(1, 0))
    c.fix_width(layer=(1, 0), min_width=1.0)
    # gdsfactory10's own arithmetic: a morphological opening — erode by
    # half the width, then dilate by it — so the numbers are gdsfactory10's, not
    # gdsfactory's KLayout region's (entry 5's accepted divergence, for slopes).
    # The join is now the miter of the default `corner_mode` (DIVERGENCES.md,
    # "Region arithmetic uses a miter join"), which moves a non-orthogonal
    # outline's own value; gdsfactory's `fix_width` is a different repair
    # (50.9588), as this test has always accepted.
    area_expected = 54.425109
    assert np.isclose(c.area((1, 0)), area_expected), (
        f"{c.area((1, 0))} != {area_expected}"
    )


@gf.cell
def fill_cell() -> gf.Component:
    c = gf.Component()
    c << gf.c.rectangle(layer=(2, 0), size=(1, 1))
    return c


def test_fill() -> None:
    c = gf.Component()
    _ = c << gf.c.ellipse(layer=(1, 0), radii=(20, 30))
    _ = c << gf.c.triangle(layer=(2, 0))

    c.fill(
        fill_cell=fill_cell(),
        fill_layers=[("WG", -1)],
        exclude_layers=[((2, 0), 10)],
        x_space=1,
        y_space=1,
    )
    fill_area = c.area((2, 0))
    # gdsfactory10's own tiling: a reference tiling anchored at the
    # component's lower-left corner, with a cell placed only where its bbox fits
    # wholly in the fill-minus-exclude region. The region's keepout is a
    # `buffer`, and the miter join (DIVERGENCES.md) now sizes it as KLayout's
    # default does, so the count is 264 — the same tiling gdsfactory draws
    # (verified against the installed gdsfactory).
    expected_fill_area = 264
    assert np.isclose(fill_area, expected_fill_area), (
        f"{fill_area} != {expected_fill_area}"
    )


def test_component_to_3d() -> None:
    c = gf.Component()
    c.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(1, 0))
    c.to_3d()


def test_component_all_angle_add_port() -> None:
    c = gf.ComponentAllAngle()

    port1 = c.add_port(
        name="p1",
        center=(10, 20),
        width=0.5,
        orientation=90,
        layer="WG",
        port_type="optical",
    )
    assert port1.name == "p1"
    assert port1.width == 0.5
    assert port1.orientation == 90
    assert port1.port_type == "optical"
    assert port1.center == (10, 20)

    port2 = c.add_port(
        name="p2",
        center=gf.kdb.DPoint(30, 40),
        width=1.0,
        orientation=0,
        layer="WG",
        port_type="electrical",
    )
    assert port2.name == "p2"
    assert port2.width == 1.0
    assert port2.orientation == 0
    assert port2.port_type == "electrical"
    assert port2.center == (30, 40)

    port3 = c.add_port(
        name="p3",
        center=(50, 60),
        orientation=180,
        cross_section="strip",
        port_type="optical",
    )
    assert port3.name == "p3"
    assert port3.orientation == 180
    assert port3.port_type == "optical"
    assert port3.center == (50, 60)

    with pytest.raises(ValueError, match="Must specify center"):
        c.add_port(name="p5", width=0.5, orientation=90, layer="WG")

    with pytest.raises(ValueError, match="Must specify layer or cross_section"):
        c.add_port(name="p6", center=(0, 0), width=0.5, orientation=90)

    with pytest.raises(ValueError, match="Must specify width or cross_section"):
        c.add_port(name="p7", center=(0, 0), orientation=90, layer="WG")

    with pytest.warns(UserWarning, match="Port type invalid not in"):
        c.add_port(
            name="p8",
            center=(0, 0),
            width=0.5,
            orientation=90,
            layer="WG",
            port_type="invalid",
        )


def test_component_write_gds(tmp_path: pathlib.Path) -> None:
    c = gf.Component(name="test_component_all_angle_write_gds")

    with pytest.warns(UserWarning, match="gdspath and gdsdir have both been specified"):
        c.write_gds(
            gdspath=tmp_path / "test_component_write_gds.gds",
            gdsdir=tmp_path,
        )

    path = c.write_gds(with_metadata=False)
    assert path.exists()

    path = c.write_gds(gdsdir=tmp_path)
    assert path.exists()
    assert path.parent == tmp_path

    path = c.write_gds(gdspath=tmp_path / "custom_name.gds")
    assert path.exists()
    assert path.name == "custom_name.gds"
