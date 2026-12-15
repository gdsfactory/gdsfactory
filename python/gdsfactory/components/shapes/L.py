import gdsfactory as gf
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell
def L(width=1.0, size=(10.0, 20.0), layer="MTOP", port_type="electrical"):
    """Generates an 'L' geometry with ports on both ends.

    Based on phidl.

    Args:
        width: of the line.
        size: length and height of the base.
        layer: spec.
        port_type: for port.

    Notes:
        An L: a `size[0]` arm and a `size[1]` arm meeting at the origin, ports at
        their ends (`e1` up, `e2` right).
    """
    return cf.L(width=width, size=size, layer=layer, port_type=port_type)
