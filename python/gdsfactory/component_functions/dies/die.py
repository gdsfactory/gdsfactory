"""dies.die: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["die"]


def die(
    size: tuple[float, float] = (10000.0, 10000.0),
    street_width: float = 100.0,
    street_length: float = 1000.0,
    die_name: str | None = "chip99",
    text_size: float = 100.0,
    text_location: str = "SW",
    layer: gt.LayerSpec = "FLOORPLAN",
    bbox_layer: gt.LayerSpec | None = "FLOORPLAN",
    text_layer: gt.LayerSpec = "WG",
    text: gt.ComponentSpecOrComponent = "text",
    draw_corners: bool = False,
) -> gf.Component:
    """Returns die with optional markers marking the boundary of the die.

    Args:
        size: x, y dimensions of the die.
        street_width: Width of the corner marks for die-sawing.
        street_length: Length of the corner marks for die-sawing.
        die_name: Label text. If None, no label is added.
        text_size: Label text size.
        text_location: {'NW', 'N', 'NE', 'SW', 'S', 'SE'} or (x, y) coordinate.
        layer: For street widths. None to not draw the street widths.
        bbox_layer: optional bbox layer drawn bounding box around the die.
        text_layer: Layer for the die name text.
        text: function use for generating text. Needs to accept text, size, layer.
        draw_corners: True draws only corners. False draws a square die.

    Notes:
        A die floorplan: four corner street marks and a bounding box on
        `FLOORPLAN`, with `die_name` set by the `text` factory at `text_location`
        (a compass point or an (x, y) pair).
    """
    sx = size[0] / 2
    sy = size[1] / 2
    floorplan = get_layer(layer)
    c = gf.Component("die")
    if not draw_corners:
        street_length = sx
    xpts = np.array(
        [
            sx,
            sx,
            sx - street_width,
            sx - street_width,
            sx - street_length,
            sx - street_length,
        ]
    )
    if not draw_corners:
        street_length = sy
    ypts = np.array(
        [
            sy,
            sy - street_length,
            sy - street_length,
            sy - street_width,
            sy - street_width,
            sy,
        ]
    )
    for xsign in (1, -1):
        for ysign in (1, -1):
            c.add_polygon(np.column_stack((xsign * xpts, ysign * ypts)), floorplan)
    if bbox_layer is not None:
        c.add_polygon(
            np.array([(sx, sy), (sx, -sy), (-sx, -sy), (-sx, sy)]),
            get_layer(bbox_layer),
        )
    if die_name:
        t = c << gf.get_component(text, text=die_name, size=text_size, layer=text_layer)
        d = street_width + 20
        if isinstance(text_location, str):
            tll = text_location.upper()
            if tll == "N":
                t.x, t.ymax = 0, sy - d
            elif tll == "NE":
                t.xmax, t.ymax = sx - d, sy - d
            elif tll == "NW":
                t.xmin, t.ymax = -sx + d, sy - d
            elif tll == "S":
                t.x, t.ymin = 0, -sy + d
            elif tll == "SE":
                t.xmax, t.ymin = sx - d, -sy + d
            elif tll == "SW":
                t.xmin, t.ymin = -sx + d, -sy + d
            else:
                raise ValueError(
                    f"Invalid text_location: {text_location} not in N, NE, NW, S, SE, SW"
                )
        else:
            t.x, t.y = text_location
    return c
