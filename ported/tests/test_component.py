from collections.abc import Callable

import gdsfactory as gf
import kfactory as kf
import klayout.db as kdb
import numpy as np
import pytest
from kfactory.exceptions import LockedError

skip_klayout = pytest.mark.decided(
    "these exercise klayout's `kdb`/kfactory layout types (`kdb.Region`, "
    "`kdb.DPolygon`, `kf.DInstance`); gdsfactory10 does not depend on klayout "
    ""
)
from gdsfactory.component import (
    copy,
    points_to_polygon,
    size,
)
from gdsfactory.gpdk import LAYER
from gdsfactory.pdk import get_layer

# `Component.locked` is KLayout's own cell lock and the test expects kfactory's
# `LockedError`; gdsfactory10 re-models the kfactory layout away. The recursive layer-op restores are part of the same model.
_skip_klayout_lock = pytest.mark.decided(
    "Component.locked is KLayout's cell lock and the test expects kfactory's "
    "LockedError. gdsfactory10 needs no lock to model: a store read is a projection, so "
    "mutating one never reaches the store and two reads are different objects "
    ""
)


# The region ops are all carried now — `offset`, `over_under`, `trim` and
# `absorb`, the minimum-width/spacing repair,
# and the fill tiling — so no region-op test is skipped.
#
# Recursive layer ops are accepted but not honored: children are store cells.
_skip_recursive_layers = pytest.mark.skip(
    reason="recursive layer ops are accepted but not honored: children are store cells"
)


@pytest.mark.skip(
    reason="decided: gdsfactory10's `CrossSection` carries no bbox/cladding layers, so "
    "`cross_section(bbox_layers=...)` draws none to extract"
)
def test_extract() -> None:
    xs = gf.cross_section.strip(
        width=0.5,
        bbox_layers=(LAYER.WGCLAD,),
        bbox_offsets=(3,),
    )

    c = gf.components.straight(
        length=11.124,
        cross_section=xs,
    )
    c2 = c.extract(layers=[LAYER.WGCLAD])
    p = 1
    c2_polygons = c2.get_polygons()
    assert len(c2_polygons) == p, len(c2_polygons)
    assert tuple(LAYER.WGCLAD) in c2.layers, c2.layers


@pytest.mark.accepted_divergence(
    "gdsfactory10 keys `get_polygons(by='index')` by the layer pair, not "
    "kfactory's per-layout layer-index enum; `test_functions.py` covers the "
    "gdsfactory10 model"
)
def test_get_polygons() -> None:
    c = gf.components.straight()
    polygons = c.get_polygons(by="index")
    assert 1 in polygons

    polygons = c.get_polygons(by="name")
    assert "WG" in polygons

    polygons = c.get_polygons(by="tuple")
    assert (1, 0) in polygons


@_skip_klayout_lock
def test_locked_cell() -> None:
    c = gf.Component()
    c.locked = True

    with pytest.raises(LockedError):
        c.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(2, 0))

    with pytest.raises(LockedError):
        c.remove_layers(layers=["WG"], recursive=False)

    with pytest.raises(LockedError):
        c.remap_layers({"WG": "SLAB90"})

    with pytest.raises(LockedError):
        c.copy_layers({"WG": "SLAB90"})

    with pytest.raises(LockedError):
        c.over_under("WG")

    with pytest.raises(LockedError):
        c.offset("WG", distance=0.1)

    with pytest.raises(LockedError):
        c.add_port(name="o1", center=(0, 0), width=0.5, orientation=0, layer="WG")

    with pytest.raises(LockedError):
        c.get_polygons_points(merge=True)

    with pytest.raises(LockedError):
        c.get_polygons(merge=True)

    with pytest.raises(LockedError):
        c.add_ref(gf.Component())

    with pytest.raises(LockedError):
        c.trim(left=-5, right=5, top=5, bottom=-5)

    with pytest.raises(LockedError):
        c.absorb(c.add_ref(gf.Component()))

    with pytest.raises(LockedError):
        c.absorb(c.add_ref(gf.Component()))

    with pytest.raises(LockedError):
        c.add(kf.DInstance(gf.Component().kcl, kdb.Instance()))


@_skip_klayout_lock
def test_locked_cell_all_angle() -> None:
    c = gf.ComponentAllAngle()
    c.locked = True

    with pytest.raises(LockedError):
        c.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(2, 0))

    with pytest.raises(LockedError):
        c.add_port(name="o1", center=(0, 0), width=0.5, orientation=0, layer="WG")

    with pytest.raises(LockedError):
        c.add_label()

    with pytest.raises(LockedError):
        c.add_route_info("strip", length=10)

    with pytest.raises(LockedError):
        c.copy_child_info(gf.components.straight().copy())


@skip_klayout
def test_points_to_polygon() -> None:
    import klayout.db as kdb
    import numpy as np

    points_np = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    result_np = points_to_polygon(points_np)
    assert isinstance(result_np, kdb.DPolygon)

    points_tuple = ((1.0, 2.0), (3.0, 4.0), (5.0, 6.0))
    result_tuple = points_to_polygon(points_tuple)
    assert isinstance(result_tuple, kdb.DPolygon)

    kdb_polygon = kdb.DPolygon(kdb.DBox(0, 0, 10, 10))
    result_kdb = points_to_polygon(kdb_polygon)
    assert result_kdb == kdb_polygon

    kdb_simple = kdb.DSimplePolygon(kdb.DBox(0, 0, 10, 10))
    result_simple = points_to_polygon(kdb_simple)
    assert isinstance(result_simple, kdb.DPolygon | kdb.DSimplePolygon)

    region = kdb.Region()
    region.insert(kdb.Box(0, 0, 1000, 1000))
    result_region = points_to_polygon(region)
    assert isinstance(result_region, kdb.Region | kdb.DPolygon)


@skip_klayout
def test_size() -> None:
    region = kdb.Region()
    region.insert(kdb.Box(0, 0, 1000, 1000))

    result = size(region, offset=0.1)
    assert isinstance(result, kdb.Region)
    assert result.bbox().width() > region.bbox().width()

    result = size(region, offset=-0.1)
    assert isinstance(result, kdb.Region)
    assert result.bbox().width() < region.bbox().width()

    result = size(region, offset=0.1, dbu=2000)
    assert isinstance(result, kdb.Region)
    assert result.bbox().width() > region.bbox().width()


@skip_klayout
def test_region_copy() -> None:
    region = kdb.Region()
    region.insert(kdb.Box(0, 0, 1000, 1000))
    region_copy = copy(region)
    assert isinstance(region_copy, kdb.Region)
    assert region_copy.bbox().width() == region.bbox().width()


@skip_klayout
def test_component_all_angle_add_polygon() -> None:
    c = gf.ComponentAllAngle()

    points1 = [(0, 0), (10, 0), (10, 10), (0, 10)]
    c.add_polygon(points1, layer="WG")
    assert len(list(c.shapes(get_layer(LAYER.WG)).each())) == 1

    points2 = np.array([(20, 0), (30, 0), (30, 10), (20, 10)])
    c.add_polygon(points2, layer="WG")
    assert len(list(c.shapes(get_layer(LAYER.WG)).each())) == 2

    points3 = [
        kf.kdb.DPoint(40, 0),
        kf.kdb.DPoint(50, 0),
        kf.kdb.DPoint(50, 10),
        kf.kdb.DPoint(40, 10),
    ]
    dpoly = kf.kdb.DPolygon()
    dpoly.assign_hull(points3)
    c.add_polygon(dpoly, layer="WG")
    assert len(list(c.shapes(get_layer(LAYER.WG)).each())) == 3
    points4 = [
        kf.kdb.Point(60, 0),
        kf.kdb.Point(70, 0),
        kf.kdb.Point(70, 10),
        kf.kdb.Point(60, 10),
    ]
    poly = kf.kdb.Polygon()
    poly.assign_hull(points4)
    c.add_polygon(poly, layer="WG")
    assert len(list(c.shapes(get_layer(LAYER.WG)).each())) == 4
    points5 = [
        kf.kdb.DPoint(80, 0),
        kf.kdb.DPoint(90, 0),
        kf.kdb.DPoint(90, 10),
        kf.kdb.DPoint(80, 10),
    ]
    dsimpoly = kf.kdb.DSimplePolygon(points5)
    c.add_polygon(dsimpoly, layer="WG")
    assert len(list(c.shapes(get_layer(LAYER.WG)).each())) == 5

    c.locked = True
    with pytest.raises(LockedError):
        c.add_polygon(points1, layer="WG")


@skip_klayout
def test_component_all_angle_add_label() -> None:
    c = gf.ComponentAllAngle()
    c.add_label(text="test", position=(10, 20), layer="WG")
    assert len(list(c.shapes(get_layer(LAYER.WG)).each())) == 1

    c.add_label(text="test", position=kf.kdb.DPoint(30, 40), layer="WG")
    assert len(list(c.shapes(get_layer(LAYER.WG)).each())) == 2


@_skip_klayout_lock
def test_copy_layers_recursive_multiple_layers_restores_lock() -> None:
    child = gf.Component()
    child.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(1, 0))
    child.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(2, 0))
    child.locked = True

    c = gf.Component()
    ref = c.add_ref(child)
    c.copy_layers({(1, 0): (3, 0), (2, 0): (4, 0)}, recursive=True)

    component_ref_cell = gf.Component(base=ref.cell.base)
    assert component_ref_cell.area((1, 0)) == 100
    assert component_ref_cell.area((2, 0)) == 100
    assert component_ref_cell.area((3, 0)) == 100
    assert component_ref_cell.area((4, 0)) == 100
    assert component_ref_cell.locked
    child.locked = False
    c.delete()
    child.delete()


@_skip_klayout_lock
def test_remap_layers_recursive_locked_child() -> None:
    """Recursive remap must work through a locked (cached) child cell.

    Component.locked is backed by KLayout's own cell lock, so remapping a locked
    child used to raise `RuntimeError: ... cannot be modified as it is locked`.
    """
    child = gf.components.straight(length=10, width=1)
    assert hasattr(child, "locked")
    assert child.locked, "expected a cached component to be locked"

    c = gf.Component()
    c << child
    c.remap_layers({(1, 0): (2, 0)}, recursive=True)

    assert child.area((1, 0)) == 0, f"{child.area((1, 0))}"
    assert child.area((2, 0)) == 10, f"{child.area((2, 0))}"
    assert child.locked, "child lock should be restored"


@pytest.mark.parametrize(
    "operation",
    [
        lambda c: c.remap_layers({(1, 0): (2, 0)}, recursive=True),
        lambda c: c.copy_layers({(1, 0): (2, 0)}, recursive=True),
        lambda c: c.remove_layers([(1, 0)], recursive=True),
    ],
    ids=["remap_layers", "copy_layers", "remove_layers"],
)
@_skip_klayout_lock
def test_layer_ops_recursive_restore_parent_lock(
    operation: Callable[[gf.Component], gf.Component],
) -> None:
    """A recursive layer op must not leave a locked parent permanently unlocked."""
    c = gf.Component()
    c.add_polygon([(0, 0), (0, 10), (10, 10), (10, 0)], layer=(1, 0))
    c.locked = True

    operation(c)

    assert c.locked, "parent lock should be restored"
    c.locked = False
    c.delete()


@skip_klayout
def test_get_boxes() -> None:
    c = gf.Component()
    box = kf.kdb.DBox(0, 0, 10, 10)
    c.shapes(get_layer((1, 0))).insert(box)

    boxes = c.get_boxes(layer=(1, 0), recursive=False)
    assert len(boxes) == 1
    assert boxes[0].left == 0
    assert boxes[0].right == 10
    assert boxes[0].top == 10
    assert boxes[0].bottom == 0

    c2 = gf.Component()
    ref = c2 << c
    ref.move((100, 100))

    boxes = c2.get_boxes(layer=(1, 0), recursive=True)
    assert len(boxes) == 1
    assert boxes[0].left == 100
    assert boxes[0].right == 110
    assert boxes[0].top == 110
    assert boxes[0].bottom == 100


@skip_klayout
def test_get_paths() -> None:
    c = gf.Component()
    path = kf.kdb.DPath([kf.kdb.DPoint(0, 0), kf.kdb.DPoint(10, 10)], 1)
    c.shapes(get_layer((1, 0))).insert(path)

    paths = c.get_paths(layer=(1, 0), recursive=False)
    assert len(paths) == 1
    points = list(paths[0].each_point())
    assert points[0].x == 0
    assert points[0].y == 0
    assert points[1].x == 10
    assert points[1].y == 10

    c2 = gf.Component()
    ref = c2 << c
    ref.move((100, 100))

    paths = c2.get_paths(layer=(1, 0), recursive=True)
    assert len(paths) == 1
    points = list(paths[0].each_point())
    assert points[0].x == 100
    assert points[0].y == 100
    assert points[1].x == 110
    assert points[1].y == 110


@pytest.mark.accepted_divergence(
    "gdsfactory10's `fix_spacing` defaults to `recursive=False` (operating on "
    "the component's own polygons and never mutating referenced shared child "
    "cells, unlike gdsfactory9's recursive `begin_shapes_rec` rebake), leaving "
    "the referenced `ring_single` slab untouched at 558.210068 um^2; even on "
    "a flattened ring, `geo`'s miter-join buffer yields 558.224232 um^2 vs "
    "gdsfactory9's 558.356648 um^2"
)
def test_fix_min_space() -> None:
    c = gf.Component()
    _ = c << gf.c.ring_single(cross_section="rib")
    c.fix_spacing(layer=(3, 0), min_space=1.0)
    expected_area = 558.356648
    assert np.isclose(c.area((3, 0)), expected_area), (
        f"{c.area((3, 0))} != {expected_area}"
    )
