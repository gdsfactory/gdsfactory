import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["circle"]


@gf.cell
def circle(
    radius: float = 10.0,
    angle_resolution: float = 2.5,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Generate a circle geometry.

    Args:
        radius: of the circle.
        angle_resolution: number of degrees per point.
        layer: layer.

    Notes:
        A circle centred on the origin.
    """
    return cf.circle(radius=radius, angle_resolution=angle_resolution, layer=layer)
