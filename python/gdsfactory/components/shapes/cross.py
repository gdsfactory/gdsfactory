import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["cross"]


@gf.cell
def cross(
    length: float = 10.0,
    width: float = 3.0,
    layer: gt.LayerSpec = "WG",
    port_type: str | None = None,
) -> gf.Component:
    """Returns a cross from two rectangles of length and width.

    Args:
        length: float Length of the cross from one end to the other.
        width: float Width of the arms of the cross.
        layer: layer for geometry.
        port_type: None, optical, electrical.

    Notes:
        Two `width`-wide bars, `length` long, crossing at the origin.
    """
    return cf.cross(length=length, width=width, layer=layer, port_type=port_type)
