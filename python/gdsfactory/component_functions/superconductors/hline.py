"""superconductors.hline: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["hline"]


def hline(
    length: float = 10.0,
    width: float = 0.5,
    layer: gt.LayerSpec = "WG",
    port_type: str = "optical",
) -> gf.Component:
    """Creates a horizontal straight line component with ports on east and west sides.

    This component is commonly used in photonic and superconducting circuits as a basic
    waveguide or transmission line element. It creates a rectangular polygon with ports
    at both ends for easy connection to other components.

    Args:
        length: Length of the line in microns. Must be positive.
        width: Width of the line in microns. Must be positive.
        layer: Layer specification for the line (default: "WG"). Can be a string or a tuple of (layer, datatype).
        port_type: Type of port to create (default: "optical"). Common values are "optical" for photonic circuits or "electrical" for superconducting circuits.

    Returns:
        Component: A gdsfactory Component object containing:
            - A rectangular polygon representing the line
            - Two ports named "o1" (west) and "o2" (east)
            - Component info with width and length values

    Note:
        - The line is centered vertically at y=0
        - Port "o1" is at x=0 with orientation 180° (west)
        - Port "o2" is at x=length with orientation 0° (east)
        - If length or width is 0 or negative, no polygon is created but ports are still added

    Notes:
        A horizontal line `length` long from the origin, ports `o1` west and
        `o2` east.
    """
    c = gf.Component("hline")
    lay = get_layer(layer)
    if length > 0 and width > 0:
        c.add_rectangle(lay, 0, -width / 2, length, width / 2)
    c.add_port("o1", 0.0, 0.0, 180, gf.rect(lay, width), port_type=port_type)
    c.add_port("o2", length, 0.0, 0, gf.rect(lay, width), port_type=port_type)
    return c
