import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["ring"]


@gf.cell(symbol="ring-closed")
def ring(
    radius: float = 10.0,
    width: float = 0.5,
    angle_resolution: float = 2.5,
    layer: gt.LayerSpec = "WG",
    angle: float = 360.0,
    distance_resolution: float | None = None,
) -> gf.Component:
    """Returns a ring.

    Args:
        radius: ring radius.
        width: of the ring.
        angle_resolution: max number of degrees per point.
        layer: layer.
        angle: angular coverage of the ring
        distance_resolution: max distance between points. This is an alternate way to describe the resolution besides setting angle_resolution. If distance_resolution and angle_resolution are both set, distance_resolution determines the resolution.

    Notes:
        A ring of `radius` (to the waveguide centre) and `width`, as one polygon:
        the inner arc, then the outer arc back.
    """
    return cf.ring(
        radius=radius,
        width=width,
        angle_resolution=angle_resolution,
        layer=layer,
        angle=angle,
        distance_resolution=distance_resolution,
    )
