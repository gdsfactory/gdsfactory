import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["rounded_rectangle"]


@gf.cell
def rounded_rectangle(
    width: float = 20.0,
    height: float = 10.0,
    corner_radius_x: float = 3.0,
    corner_radius_y: float | None = 0.0,
    n_corner_points: int = 20,
    layer: gt.LayerSpec = "WG",
    port_type: str | None = None,
) -> gf.Component:
    """Returns a rectangle with rounded corners, centered at origin.

    Args:
        width: total width of the rectangle.
        height: total height of the rectangle.
        corner_radius_x: x-radius of the corner arcs.
        corner_radius_y: y-radius of the corner arcs. Defaults to corner_radius_x.
        n_corner_points: number of points per corner arc.
        layer: layer spec.
        port_type: None, optical, or electrical.

    Notes:
        A rectangle centred on the origin with elliptical corners
        (`corner_radius_y` 0 means the same as `corner_radius_x`).
    """
    return cf.rounded_rectangle(
        width=width,
        height=height,
        corner_radius_x=corner_radius_x,
        corner_radius_y=corner_radius_y,
        n_corner_points=n_corner_points,
        layer=layer,
        port_type=port_type,
    )
