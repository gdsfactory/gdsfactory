"""pcms.litho_ruler: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["litho_ruler"]


def litho_ruler(
    height: float = 2.0,
    width: float = 0.5,
    spacing: float = 2.0,
    scale: tuple[float, ...] = (3, 1, 1, 1, 1, 2, 1, 1, 1, 1),
    num_marks: int = 21,
    layer: gt.LayerSpec = "WG",
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Ruler structure for lithographic measurement.

    Includes marks of varying scales to allow for easy reading by eye.

    based on phidl.geometry

    Args:
        height: Height of the ruling marks in um.
        width: Width of the ruling marks in um.
        spacing: Center-to-center spacing of the ruling marks in um.
        scale: Height scale pattern of marks.
        num_marks: Total number of marks to generate.
        layer: Specific layer to put the ruler geometry on.

    Notes:
        A ruler of `num_marks` marks, `spacing` apart, their heights cycling
        through `scale`.
    """
    c = gf.Component("litho_ruler")
    rectangle_factory = gf.get_cell(rectangle)
    rectangles = {}
    pitch = spacing + width
    for n in range(num_marks):
        mark_height = height * scale[n % len(scale)]
        bar = rectangles.get(mark_height)
        if bar is None:
            bar = rectangles[mark_height] = rectangle_factory(
                size=(width, mark_height), layer=layer
            )
        mark = c << bar
        mark.movex((n - num_marks / 2) * pitch + spacing / 2.0)
    return c
