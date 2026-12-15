"""pads.rectangle_with_slits: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["rectangle_with_slits"]


def rectangle_with_slits(
    size: tuple[float, float] = (100.0, 200.0),
    layer: gt.LayerSpec = "WG",
    layer_slit: gt.LayerSpec | None = None,
    centered: bool = False,
    port_type: str | None = None,
    slit_size: tuple[float, float] = (1.0, 1.0),
    slit_column_pitch: float = 20.0,
    slit_row_pitch: float = 20.0,
    slit_enclosure: float = 10.0,
) -> gf.Component:
    """Returns a rectangle with slits.

    Metal slits reduce stress.

    Args:
        size: (tuple) Width and height of rectangle.
        layer: Specific layer to put polygon geometry on.
        layer_slit: does a boolean NOT when None.
        centered: True sets center to (0, 0), False sets south-west to (0, 0)
        port_type: for the rectangle.
        slit_size: x, y slit size.
        slit_column_pitch: pitch for columns of slits.
        slit_row_pitch: pitch for rows of slits.
        slit_enclosure: from slit to rectangle edge.

    ```text
        slit_enclosure
        _____________________________________
        |<--->                              |
        |                                   |
        |      ______________________       |
        |     |                      |      |
        |     |                      | slit_size[1]
        |  _  |______________________|      |
        |  |                                |
        |  | slit_row_pitch                 |
        |  |                                |  size[1]
        |  |   ______________________       |
        |  |  |                      |      |
        |  |  |                      |      |
        |  _  |______________________|      |
        |     <--------------------->       |
        |            slit_size[0]           |
        |___________________________________|
                        size[0]
    ```

    Notes:
        A rectangle with a grid of slits. `layer_slit` unset cuts the slits out
        of the rectangle (`gdsfactory.boolean`); given, the slits are drawn on it
        instead. `port_type` is the type of the `rectangle` child's ports, which are
        added when given (`o1`…/`e1`…, as gdsfactory9).
    """
    size_x, size_y = size
    slit_size_x, slit_size_y = slit_size
    layer_tuple = get_layer(layer)
    layer2 = (
        (layer_tuple[0], layer_tuple[1] + 1)
        if layer_slit is None
        else get_layer(layer_slit)
    )
    c = gf.Component("rectangle_with_slits")
    x0, y0 = (-size_x / 2, -size_y / 2) if centered else (0.0, 0.0)

    def add_rectangle_ports(component: gf.Component) -> None:
        if not port_type:
            return
        prefix = "o" if port_type == "optical" else "e"
        for index, (px, py, angle, width) in enumerate(
            (
                (x0, y0 + size_y / 2, 180, size_y),
                (x0 + size_x / 2, y0 + size_y, 90, size_x),
                (x0 + size_x, y0 + size_y / 2, 0, size_y),
                (x0 + size_x / 2, y0, 270, size_x),
            ),
            start=1,
        ):
            component.add_port(
                f"{prefix}{index}",
                px,
                py,
                angle,
                gf.rect(layer_tuple, width),
                port_type=port_type,
            )

    rect = gf.Component("rect")
    rect.add_rectangle(layer_tuple, x0, y0, x0 + size_x, y0 + size_y)
    columns = int((size_x - 2 * slit_enclosure) // slit_column_pitch)
    rows = int((size_y - 2 * slit_enclosure) // slit_row_pitch)
    array_width = (columns - 1) * slit_column_pitch + slit_size_x
    array_height = (rows - 1) * slit_row_pitch + slit_size_y
    dx = x0 + size_x / 2 - array_width / 2
    dy = y0 + size_y / 2 - array_height / 2
    slits = gf.Component("slits")
    for column in range(columns):
        for row in range(rows):
            sx = column * slit_column_pitch + dx
            sy = row * slit_row_pitch + dy
            slits.add_rectangle(layer2, sx, sy, sx + slit_size_x, sy + slit_size_y)
    if layer_slit is None:
        result = gf.boolean(
            rect,
            slits,
            operation="not",
            layer1=layer_tuple,
            layer2=layer2,
            layer=layer_tuple,
        )
        add_rectangle_ports(result)
        return result
    c << rect
    c << slits
    add_rectangle_ports(c)
    return c
