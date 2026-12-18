"""gdsfactory10's mirror of gdsfactory9's ``export/to_svg.py``.

As gdsfactory9's: the layer stack's derived layers are evaluated
(`get_component_with_derived_layers`), merged, and written level by level as
SVG `<path>` elements, colored from a `LayerViews` when given. gdsfactory10 writes the
merged polygons directly, without shapely.
"""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING

from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    import gdsfactory.typings as gt
    from gdsfactory._gdsf import Component
    from gdsfactory.technology.layer_stack import LayerStack
    from gdsfactory.technology.layer_views import LayerViews
    from gdsfactory.typings import LayerSpecs


__all__ = ["to_svg"]


@mirrors("gdsfactory.export.to_svg.to_svg")
def to_svg(
    component: Component,
    layer_views: LayerViews | None = None,
    layer_stack: LayerStack | None = None,
    exclude_layers: LayerSpecs | None = None,
    filename: str = "component.svg",
    scale: float = 1.0,
) -> None:
    """Write a 2D SVG file from a component, as gdsfactory9's.

    Each layer-stack level is drawn on its derived layer, in stack order, from
    the merged polygons of `get_component_with_derived_layers`.

    Args:
        component: The component to render.
        layer_views: Layer colors from Klayout Layer Properties file. Defaults to active `PDK.layer_views`.
        layer_stack: Contains thickness and zmin for each layer. Defaults to active `PDK.layer_stack`.
        exclude_layers: Layers to exclude from the SVG.
        filename: Output SVG filename.
        scale: Scaling factor for the SVG dimensions.

    Returns:
        None.

    Example:
        ```gdsf
        import pathlib
        import gdsfactory as gf
        from gdsfactory.export.to_svg import to_svg

        out = pathlib.Path("straight.svg")
        to_svg(gf.components.straight(length=10), filename=out)
        out.exists()
        ```
    """
    from gdsfactory.pdk import get_layer_stack, get_layer_tuple
    from gdsfactory.technology.layer_stack import (
        LogicalLayer,
        get_component_with_derived_layers,
    )

    layer_stack = layer_stack or get_layer_stack()
    exclude = {get_layer_tuple(layer) for layer in (exclude_layers or ())}

    derived = get_component_with_derived_layers(component, layer_stack)
    polygons_per_layer = {
        tuple(layer): polygons
        for layer, polygons in derived.get_polygons_points(
            merge=True, by="tuple"
        ).items()
    }

    (xmin, ymin), (xmax, ymax) = derived.bbox
    width = (xmax - xmin) * scale
    height = (ymax - ymin) * scale
    filename = pathlib.Path(filename)

    def color_for(layer: gt.LayerSpec) -> str:
        if layer_views is None:
            return "#808080"
        view = getattr(layer_views, "layer_views", {}).get(str(layer))
        fill = getattr(view, "fill_color", None) if view is not None else None
        if fill is None:
            return "#808080"
        return fill.as_hex() if hasattr(fill, "as_hex") else str(fill)

    lines = [
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>',
        f'<svg width="{width * 1000}" height="{height * 1000}" version="1.1" '
        'xmlns="http://www.w3.org/2000/svg">',
    ]
    written = set()
    for level in layer_stack.layers.values():
        # A derived level (e.g. `core` = WG minus the etches) is drawn on its
        # `derived_layer`, as gdsfactory's.
        if level.derived_layer is not None:
            spec = level.derived_layer.layer
        elif isinstance(level.layer, LogicalLayer):
            spec = level.layer.layer
        else:
            continue
        layer = tuple(get_layer_tuple(spec))
        if layer in exclude or layer in written:
            continue
        polygons = polygons_per_layer.get(layer)
        if not polygons:
            continue
        written.add(layer)
        color = color_for(layer)
        # A layer group, as gdsfactory's SVG: `id="layer{layer:03d}_datatype{datatype:03d}"`.
        lines.append(f'<g id="layer{layer[0]:03d}_datatype{layer[1]:03d}">')
        for polygon in polygons:
            points = " ".join(
                ("M " if i == 0 else "L ")
                + f"{(x - xmin) * scale * 1000:.3f},{(ymax - y) * scale * 1000:.3f}"
                for i, (x, y) in enumerate(polygon)
            )
            lines.append(f'<path d="{points} Z" fill="{color}" stroke="none"/>')
        lines.append("</g>")
    lines.append("</svg>")
    filename.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return None
