import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["torus"]


@gf.cell
def torus(
    inner_radius: float = 5.0,
    outer_radius: float = 10.0,
    start_angle: float = 0.0,
    end_angle: float = 360.0,
    angle_resolution: float = 2.5,
    layer: gt.LayerSpec = "WG",
    port_type: str | None = None,
) -> gf.Component:
    """Returns a torus (annular sector / ring sector) centered at origin.

    Args:
        inner_radius: inner radius.
        outer_radius: outer radius.
        start_angle: start angle in degrees.
        end_angle: end angle in degrees.
        angle_resolution: degrees per arc point.
        layer: layer spec.
        port_type: None, optical, or electrical.

    Notes:
        A ring (or a ring sector) as one polygon: the outer arc, then the inner
        arc back, which closes a full ring with a zero-width seam.
    """
    return cf.torus(
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        start_angle=start_angle,
        end_angle=end_angle,
        angle_resolution=angle_resolution,
        layer=layer,
        port_type=port_type,
    )
