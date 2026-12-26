"""gdsfactory10's mirror of gdsfactory9's ``export/to_stl.py``.

gdsfactory9 extrudes each layer's polygons through shapely + trimesh. gdsfactory10
re-models the extrusion with numpy triangles and writes an ASCII STL, one per
layer, so it stays within the numpy-only dependency set.
"""

from __future__ import annotations

import pathlib
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np

from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    from gdsfactory._gdsf import Component
    from gdsfactory.technology.layer_stack import LayerStack
    from gdsfactory.typings import LayerSpecs, PathType


__all__ = ["to_stl"]


def _triangles(
    component: Component, layer: tuple[int, int], zmin: float, height: float
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Caps use the filled set. Side walls follow only real contour edges."""
    for triangle in component._cap_triangles(layer):
        top = np.column_stack((triangle, np.full(3, zmin + height)))
        bottom = np.column_stack((triangle, np.full(3, zmin)))
        yield top[0], top[1], top[2]
        yield bottom[0], bottom[2], bottom[1]
    for polygon in component.polygon_contours(layer):
        for index, ring in enumerate((polygon.exterior, *polygon.holes)):
            points = np.asarray(ring, dtype=float)
            x, y = points.T
            signed = np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])
            if (signed > 0) != (index == 0):
                points = points[::-1]
            top = np.column_stack((points, np.full(len(points), zmin + height)))
            bottom = np.column_stack((points, np.full(len(points), zmin)))
            for i in range(len(points) - 1):
                yield bottom[i], bottom[i + 1], top[i + 1]
                yield bottom[i], top[i + 1], top[i]


def _write_stl(
    filepath: pathlib.Path,
    component: Component,
    layer: tuple[int, int],
    zmin: float,
    height: float,
    name: str,
    scale: float,
) -> None:
    lines = [f"solid {name}"]
    for a, b, c in _triangles(component, layer, zmin, height):
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length:
            normal = normal / length
        lines.append(f"facet normal {normal[0]:.6e} {normal[1]:.6e} {normal[2]:.6e}")
        lines.append("  outer loop")
        for vertex in (a * scale, b * scale, c * scale):
            lines.append(f"    vertex {vertex[0]:.6e} {vertex[1]:.6e} {vertex[2]:.6e}")
        lines.append("  endloop")
        lines.append("endfacet")
    lines.append(f"endsolid {name}")
    filepath.write_text("\n".join(lines) + "\n", encoding="utf-8")


@mirrors("gdsfactory.export.to_stl.to_stl")
def to_stl(
    component: Component,
    filepath: PathType,
    layer_stack: LayerStack | None = None,
    exclude_layers: LayerSpecs | None = None,
    hull_invalid_polygons: bool = False,
    scale: float | None = None,
) -> None:
    """Write each layer's geometry as an ASCII STL, as gdsfactory9's.

    Re-modeled: the prism is built with numpy and written as ASCII STL (no
    shapely/trimesh); `hull_invalid_polygons` is not honored. `exclude_layers`
    are `(layer, datatype)` pairs.

    Args:
        component: to export.
        filepath: filepath prefix to write STL to. Each file will have each exported layer as suffix.
        layer_stack: contains thickness and zmin for each layer.
        exclude_layers: list of layer index to exclude.
        hull_invalid_polygons: If True, replaces invalid polygons (determined by shapely.Polygon.is_valid) with its convex hull.
        scale: Optional factor by which to scale meshes before writing.

    Returns:
        None.

    Example:
        ```gdsf
        import pathlib
        import gdsfactory as gf
        from gdsfactory.export.to_stl import to_stl

        out = pathlib.Path("slab.stl")
        c = gf.components.rectangle(size=(10, 5), layer=(2, 0))
        to_stl(c, out)
        any(pathlib.Path(".").glob("slab*.stl"))
        ```
    """
    if layer_stack is None:
        from gdsfactory.pdk import get_layer_stack

        layer_stack = get_layer_stack()
    from gdsfactory.pdk import get_layer_tuple
    from gdsfactory.technology.layer_stack import get_component_with_derived_layers

    filepath = pathlib.Path(filepath)
    exclude = {get_layer_tuple(layer) for layer in (exclude_layers or ())}

    derived = get_component_with_derived_layers(component, layer_stack)
    # Levels that share a layer would overlap.
    derived.flatten(merge=True)
    wrote = False
    for level in layer_stack.layers.values():
        spec = getattr(level, "derived_layer", None) or level.layer
        if hasattr(spec, "layer"):
            spec = spec.layer
        try:
            # A name (what `get_layer_stack` holds) is resolved through the PDK.
            layer_tuple = get_layer_tuple(spec)
        except TypeError:
            continue  # a derived level that names no real layer
        if layer_tuple in exclude:
            continue
        if level.zmin is None or not derived.polygon_contours(layer_tuple):
            continue
        wrote = True
        height = level.thickness
        name = level.name or f"{layer_tuple[0]}_{layer_tuple[1]}"
        out = filepath.parent / f"{filepath.stem}_{name}{filepath.suffix}"
        _write_stl(out, derived, layer_tuple, level.zmin, height, name, scale or 1)

    if not wrote:
        raise ValueError(
            f"{component.name!r} does not have polygons in the layer stack"
        )
