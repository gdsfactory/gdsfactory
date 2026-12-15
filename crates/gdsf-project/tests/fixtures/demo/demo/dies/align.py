import gdsfactory as gf
from gdsfactory.component_functions.shapes.cross import cross
from gdsfactory.component_functions.shapes.rectangle import rectangle
import gdsfactory.component_functions as cf


@gf.cell
def add_frame(component="rectangle", width=10.0, spacing=10.0, layer="WG"):
    """Returns component with a frame around it.

    Args:
        component: Component to frame.
        width: of the frame.
        spacing: of component to frame.
        layer: frame layer.

    Notes:
        A frame `width` wide, `spacing` away, around `component` on `layer`.
    """
    return cf.add_frame(
        component=component,
        width=width,
        spacing=spacing,
        layer=layer,
        rectangle="rectangle",
    )


@gf.cell
def align_wafer(
    width=10.0,
    spacing=10.0,
    cross_length=80.0,
    layer="WG",
    layer_cladding="",
    square_corner="bottom_left",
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
    return cf.align_wafer(
        width=width,
        spacing=spacing,
        cross_length=cross_length,
        layer=layer,
        layer_cladding=layer_cladding,
        square_corner=square_corner,
        cross="cross",
        rectangle="rectangle",
    )
