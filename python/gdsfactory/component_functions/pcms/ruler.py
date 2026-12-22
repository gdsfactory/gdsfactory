"""pcms.ruler: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["ruler"]


def ruler(
    height_long: float = 55.0,
    height_short: float = 5.0,
    height_numbered: float = 10.0,
    width: float = 2.0,
    spacing: float = 5.0,
    layer: gt.LayerSpec = "WG",
    text_size: float = 3.5,
    marks: tuple[float | None, ...] = (
        -100,
        None,
        -90,
        None,
        -80,
        None,
        -70,
        None,
        -60,
        None,
        -50,
        None,
        -40,
        None,
        -30,
        None,
        -20,
        None,
        -10,
        None,
        0,
    ),
    long_marks: tuple[float, ...] = (-50, 0),
    bbox_layers: tuple[gt.LayerSpec, ...] | None = None,
    bbox_offset: float = 3.0,
    *,
    rectangle: gt.ComponentSpecOrComponent,
    text_rectangular: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Ruler structure for lithographic measurement.

    Includes marks of varying scales to allow for easy reading by eye.

    Args:
        height_long: Height of the long ruling marks in um.
        height_short: Height of the short ruling marks in um.
        height_numbered: Height of the numbered ruling marks in um.
        width: Width of the ruling marks in um.
        spacing: Center-to-center spacing of the ruling marks in um.
        layer: Specific layer to put the ruler geometry on.
        text_size: Size of the text in um.
        marks: Height scale pattern of marks.
        long_marks: Marks that are long.
        bbox_layers: Layers to include in the bounding box.
        bbox_offset: Offsets for each bounding box layer.

    Notes:
        A ruler of `marks`, every other one numbered and those in `long_marks`
        `height_long` tall, `spacing` apart, the numbers turned a quarter round
        beside them. `bbox_layers` draws a bounding box grown by `bbox_offset`.
    """
    c = gf.Component("ruler")
    rectangle_factory = gf.get_cell(rectangle)
    text_factory = gf.get_cell(text_rectangular)
    rectangles = {}
    labels = {}
    ymin = 0.0
    for i, mark in enumerate(marks):
        h = height_numbered if mark else height_short
        h = height_long if mark in long_marks else h
        if mark in long_marks:
            ymin = 0.0
        else:
            ymin += height_short
        bar = rectangles.get(h)
        if bar is None:
            bar = rectangles[h] = rectangle_factory(size=(width, h), layer=layer)
        ref = c << bar
        ref.xmin = i * spacing
        ref.ymin = ymin
        if mark is not None:
            label_component = labels.get(mark)
            if label_component is None:
                label_component = labels[mark] = text_factory(
                    text=str(mark), size=text_size / 5, layer=layer
                )
            label = c << label_component
            label.rotate(90)
            label.ymin = ref.ymin + 1
            label.xmax = ref.xmin - 1
    # One box around the marks, the same on every layer: computing it after
    # each added box would grow every later layer by another bbox_offset.
    xmin, ymin, xmax, ymax = c.xmin, c.ymin, c.xmax, c.ymax
    for bbox_layer in bbox_layers or ():
        c.add_rectangle(
            get_layer(bbox_layer),
            xmin - bbox_offset,
            ymin - bbox_offset,
            xmax + bbox_offset,
            ymax + bbox_offset,
        )
    return c
