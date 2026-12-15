import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["alignment_mark_cross"]


@gf.cell
def alignment_mark_cross(
    arm_width: float = 2.0,
    arm_length: float = 20.0,
    layer: gt.LayerSpec = "WG",
    port_type: str | None = "",
) -> gf.Component:
    """Custom alignment cross mark for lithography alignment.

    Creates a cross shape centered at the origin composed of two
    overlapping rectangles (horizontal and vertical arms).

    Args:
        arm_width: Width of each arm in um.
        arm_length: Length of each arm in um (full extent from tip to tip is 2 * arm_length).
        layer: Layer specification for the cross geometry.
        port_type: Optional port type. If provided, ports are added at the four arm tips.

    Notes:
        A cross of two `arm_width` bars reaching `arm_length` from the origin;
        with a `port_type`, a port at each arm's end (`o1` west, `o2` east, `o3`
        south, `o4` north).
    """
    return cf.alignment_mark_cross(
        arm_width=arm_width, arm_length=arm_length, layer=layer, port_type=port_type
    )
