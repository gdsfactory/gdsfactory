import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["pie_arc"]


@gf.cell
def pie_arc(
    radius: float = 10.0,
    radius_y: float | None = 0.0,
    start_angle: float = 0.0,
    end_angle: float = 90.0,
    angle_resolution: float = 2.5,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns a pie-shaped arc (sector/wedge), centered at origin.

    The shape is a closed polygon from the origin along two radial lines
    connected by an elliptical arc.

    Args:
        radius: x-radius (or uniform radius if radius_y is None).
        radius_y: y-radius for elliptical arc. Defaults to radius.
        start_angle: start angle in degrees.
        end_angle: end angle in degrees.
        angle_resolution: degrees per arc point.
        layer: layer spec.

    Notes:
        A pie slice from the origin; `radius_y` (when not 0) makes it elliptical.
    """
    return cf.pie_arc(
        radius=radius,
        radius_y=radius_y,
        start_angle=start_angle,
        end_angle=end_angle,
        angle_resolution=angle_resolution,
        layer=layer,
    )
