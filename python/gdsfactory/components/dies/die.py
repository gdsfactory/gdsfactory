import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["die"]


@gf.cell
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
    return cf.die(
        size=size,
        street_width=street_width,
        street_length=street_length,
        die_name=die_name,
        text_size=text_size,
        text_location=text_location,
        layer=layer,
        bbox_layer=bbox_layer,
        text_layer=text_layer,
        text=text,
        draw_corners=draw_corners,
    )
