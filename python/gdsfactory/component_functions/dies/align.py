"""dies.align: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.shapes.cross import cross
from gdsfactory.component_functions.shapes.rectangle import rectangle


def add_frame(
    component="rectangle", width=10.0, spacing=10.0, layer="WG", *, rectangle
):
    """Returns component with a frame around it.

    Args:
        component: Component to frame.
        width: of the frame.
        spacing: of component to frame.
        layer: frame layer.

    Notes:
        A frame `width` wide, `spacing` away, around `component` on `layer`.
    """
    c = gf.Component("add_frame")
    component = gf.get_component(component)
    cref = c << component
    cref.x = 0.0
    cref.y = 0.0
    (xmin, ymin), (xmax, ymax) = component.bbox
    y = max(xmax - xmin, ymax - ymin) / 2 + spacing + width / 2
    horizontal = gf.get_cell(rectangle)(
        size=(2 * y + width, width), layer=layer, centered=True
    )
    (c << horizontal).movey(+y)
    (c << horizontal).movey(-y)
    vertical = gf.get_cell(rectangle)(size=(width, 2 * y), layer=layer, centered=True)
    (c << vertical).movex(-y)
    (c << vertical).movex(+y)
    c.flatten()
    return c


def align_wafer(
    width=10.0,
    spacing=10.0,
    cross_length=80.0,
    layer="WG",
    layer_cladding="",
    square_corner="bottom_left",
    *,
    cross,
    rectangle,
):
    """Returns cross inside a frame to align wafer.

    Args:
        width: in um.
        spacing: in um.
        cross_length: for the cross.
        layer: for the cross.
        layer_cladding: optional.
        square_corner: bottom_left, bottom_right, top_right, top_left.

    Notes:
        A wafer alignment mark: a `cross` in a square frame, a square in one
        corner (`square_corner`), and an optional cladding tile under it all.
    """
    c = gf.Component("align_wafer")
    c << gf.get_cell(cross)(length=cross_length, width=width, layer=layer)
    b = cross_length / 2 + spacing + width / 2
    w = width
    horizontal = gf.get_cell(rectangle)(size=(2 * b + w, w), layer=layer, centered=True)
    vertical = gf.get_cell(rectangle)(size=(w, 2 * b), layer=layer, centered=True)
    (c << horizontal).movey(b)
    (c << horizontal).movey(-b)
    (c << vertical).movex(-b)
    (c << vertical).movex(b)
    wsq = (cross_length + 2 * spacing) / 4
    a = width / 2 + wsq / 2 + spacing
    corners = {
        "bottom_left": (-a, -a),
        "bottom_right": (a, -a),
        "top_right": (a, a),
        "top_left": (-a, a),
    }
    (c << gf.get_cell(rectangle)(size=(wsq, wsq), layer=layer, centered=True)).move(
        corners[square_corner]
    )
    if layer_cladding:
        size = 2 * (b + spacing)
        c << gf.get_cell(rectangle)(
            size=(size, size), layer=layer_cladding, centered=True
        )
    return c
