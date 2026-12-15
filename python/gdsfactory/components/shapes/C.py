import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["C"]


@gf.cell
def C(
    width: float = 1.0,
    size: tuple[float, float] = (10.0, 20.0),
    layer: gt.LayerSpec = "WG",
    port_type: str = "electrical",
) -> gf.Component:
    """C geometry with ports on both ends.

    based on phidl.

    Args:
        width: of the line.
        size: length and height of the base.
        layer: layer spec.
        port_type: optical or electrical.

    ```text
         ______
        |       o1
        |   ___
        |  |
        |  |___
        ||<---> size[0]
        |______ o2
    ```

    Notes:
        A C: two arms `size[0]` long joined by a `size[1]` spine, ports at the
        arm ends (`o1` top, `o2` bottom).
    """
    return cf.C(width=width, size=size, layer=layer, port_type=port_type)
