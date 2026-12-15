import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["L"]


@gf.cell
def L(
    width: float = 1.0,
    size: tuple[float, float] = (10.0, 20.0),
    layer: gt.LayerSpec = "MTOP",
    port_type: str = "electrical",
) -> gf.Component:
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
