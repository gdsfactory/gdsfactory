"""gdsfactory10's mirror of gdsfactory9's ``export/to_3d.py``.

gdsfactory9 returns a trimesh ``Scene``; gdsfactory10 does too, when `trimesh` is
available (it is a test dependency, not a gdsfactory10 one), extruding each layer
level's polygons between its `zmin` and `zmin + thickness`. A level with
`background` fills the component bounding box, with `background_exclude_layers`
etched through it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from gdsfactory import _gdsf
from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    import trimesh

    import gdsfactory as gf
    import gdsfactory.typings as gt
    from gdsfactory._component import PolygonContours
    from gdsfactory._gdsf import Component
    from gdsfactory.technology.layer_stack import LayerStack
    from gdsfactory.technology.layer_views import LayerView, LayerViews
    from gdsfactory.typings import LayerSpecs, PathType


__all__ = ["Mesh", "to_3d"]


@dataclass
class Mesh:
    """An extruded layer: its triangles, layer name and z range (microns)."""

    name: str
    layer: tuple[int, int]
    zmin: float
    height: float
    triangles: list = field(default_factory=list)


def _layer_tuple(spec: gt.LayerSpec) -> tuple[int, int]:
    """A `(layer, datatype)` pair from a `LogicalLayer`, a pair, or a name."""
    if hasattr(spec, "layer"):
        spec = spec.layer
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        return (int(spec[0]), int(spec[1]))
    from gdsfactory import get_layer

    return tuple(get_layer(spec))


def _prism(
    polygon: Sequence[tuple[float, float]], zmin: float, height: float
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    points = np.asarray(polygon, dtype=float)
    if len(points) >= 2 and np.allclose(points[0], points[-1]):
        points = points[:-1]
    n = len(points)
    if n < 3:
        return
    top = np.column_stack((points, np.full(n, zmin + height)))
    bottom = np.column_stack((points, np.full(n, zmin)))
    for i in range(1, n - 1):
        yield top[0], top[i], top[i + 1]
        yield bottom[0], bottom[i + 1], bottom[i]
    for i in range(n):
        j = (i + 1) % n
        yield bottom[i], bottom[j], top[j]
        yield bottom[i], top[j], top[i]


def _extrude_polygons(
    polygons: Sequence[PolygonContours], zmin: float, height: float
) -> trimesh.Trimesh | None:
    """A `trimesh.Trimesh` for `polygons` extruded between `zmin` and
    `zmin + height`."""
    import trimesh
    from shapely.geometry import Polygon

    meshes = []
    for polygon in polygons:
        shape = Polygon(polygon.exterior, polygon.holes)
        if not shape.is_valid:
            shape = shape.buffer(0)
        if shape.is_empty:
            continue
        mesh = trimesh.creation.extrude_polygon(shape, height=height)
        mesh.apply_translation((0.0, 0.0, zmin))
        meshes.append(mesh)
    if not meshes:
        return None
    mesh = trimesh.util.concatenate(meshes)
    assert isinstance(mesh, trimesh.Trimesh)
    return mesh


def _background_mesh(
    component: _gdsf.Component,
    level: gf.technology.LayerLevel,
    polygons_of: Callable[[tuple[int, int]], list[PolygonContours]],
) -> trimesh.Trimesh | None:
    """The component's bounding box as a solid, with `background_exclude_layers`
    cut through it."""
    import trimesh
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union

    (xmin, ymin), (xmax, ymax) = component.bbox
    outer = box(xmin, ymin, xmax, ymax)
    holes = []
    for layer in level.background_exclude_layers:
        for polygon in polygons_of(_layer_tuple(layer)):
            shape = Polygon(polygon.exterior, polygon.holes)
            if not shape.is_valid:
                shape = shape.buffer(0)
            if not shape.is_empty:
                holes.append(shape)
    shape = outer.difference(unary_union(holes)) if holes else outer
    parts = list(shape.geoms) if shape.geom_type == "MultiPolygon" else [shape]
    pieces = [
        trimesh.creation.extrude_polygon(part, height=level.thickness)
        for part in parts
        if not part.is_empty
    ]
    if not pieces:
        return None
    mesh = trimesh.util.concatenate(pieces)
    assert isinstance(mesh, trimesh.Trimesh)
    mesh.apply_translation((0.0, 0.0, level.zmin))
    return mesh


def _face_color(view: LayerView) -> np.ndarray | None:
    """The hex `fill_color` of a view as RGBA at half opacity, as gdsfactory9's."""
    from trimesh.visual.color import hex_to_rgba

    from gdsfactory.technology.color_utils import ensure_six_digit_hex_color

    if not view.fill_color:
        return None
    try:
        rgba = hex_to_rgba(ensure_six_digit_hex_color(str(view.fill_color)))
    except ValueError:  # not hex, e.g. a color name
        return None
    rgba[3] = 128
    return rgba


@mirrors("gdsfactory.export.to_3d.to_3d")
def to_3d(
    component: Component,
    layer_views: LayerViews | str | PathType | None = None,
    layer_stack: LayerStack | None = None,
    exclude_layers: LayerSpecs | None = None,
) -> trimesh.Scene:
    """A `trimesh.Scene` of the layer stack, as gdsfactory9's `to_3d`.

    Each level's own polygons are extruded; a `background` level fills the
    component's bounding box. `exclude_layers` are names or `(layer, datatype)`
    pairs. A stack that yields no geometry raises `ValueError`.

    A level takes the hex `fill_color` of the view of its layer at half opacity,
    and stays grey without one. It is left out if the view is not visible, unless
    it is a `background` level.

    Args:
        component: to extrude in 3D.
        layer_views: layer colors from Klayout Layer Properties file. Defaults to active PDK.layer_views.
        layer_stack: contains thickness and zmin for each layer. Defaults to active PDK.layer_stack.
        exclude_layers: list of layer index to exclude.

    Returns:
        A `trimesh.Scene` containing the extruded layers.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.export.to_3d import to_3d

        try:
            scene = to_3d(gf.components.straight(length=10))
            print(len(scene.geometry))
        except ModuleNotFoundError as err:
            print(f"optional dependency not installed: {err}")
        ```
    """
    import trimesh
    from trimesh.visual import ColorVisuals

    from gdsfactory.pdk import get_technology

    views = (
        _gdsf.LayerViews(layer_views) if layer_views else get_technology().layer_views
    )
    if layer_stack is None:
        from gdsfactory.pdk import get_layer_stack

        layer_stack = get_layer_stack()
    exclude = {_layer_tuple(layer) for layer in (exclude_layers or ())}

    flat = component.copy()
    if list(flat.insts):
        flat.flatten()

    def polygons_of(layer_tuple: tuple[int, int]) -> list[PolygonContours]:
        return flat.polygon_contours(layer_tuple)

    geometry = {}
    for name, level in layer_stack.layers.items():
        # A derived level (e.g. `core` = WG minus the etches) is read through the
        # real layer it derives from.
        spec = getattr(level, "derived_layer", None) or level.layer
        try:
            layer_tuple = _layer_tuple(spec)
        except TypeError:
            continue
        if layer_tuple in exclude:
            continue
        view = views.get_from_tuple(layer_tuple) if views else None
        if view and not view.visible and not level.background:
            continue
        if level.zmin is None or level.thickness is None:
            raise ValueError(f"layer {name!r}: zmin and thickness are both required")
        if level.background:
            mesh = _background_mesh(flat, level, polygons_of)
        else:
            mesh = _extrude_polygons(
                polygons_of(layer_tuple), level.zmin, level.thickness
            )
        if mesh is not None and len(mesh.faces):
            color = _face_color(view) if view else None
            if color is not None and isinstance(mesh.visual, ColorVisuals):
                mesh.visual.face_colors = color
            geometry[name] = mesh
    if not geometry:
        raise ValueError("to_3d: no polygons to extrude")
    return trimesh.Scene(geometry)
