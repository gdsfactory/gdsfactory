"""shapes.cross: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["cross"]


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
    c = gf.Component("cross")
    lay = get_layer(layer)
    c.add_rectangle(lay, -width / 2, -length / 2, width / 2, length / 2)
    c.add_rectangle(lay, -length / 2, -width / 2, length / 2, width / 2)
    if port_type:
        prefix = "o" if port_type == "optical" else "e"
        for index, (x, y, angle) in enumerate(
            (
                (length / 2, 0, 0),
                (-length / 2, 0, 180),
                (0, length / 2, 90),
                (0, -length / 2, 270),
            )
        ):
            c.add_port(
                f"{prefix}{index + 1}",
                x,
                y,
                angle,
                gf.rect(lay, width),
                port_type=port_type,
            )
        names = [f"{prefix}{index + 1}" for index in range(4)]
        from gdsfactory.component_functions._geometry import auto_rename_ports

        auto_rename_ports(
            c,
            names if port_type == "optical" else [],
            names if port_type != "optical" else [],
        )
        if port_type == "electrical":
            c.add_pin("pad", [f"e{index + 1}" for index in range(4)])
    return c
