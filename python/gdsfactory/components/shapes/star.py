import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["star"]


@gf.cell
def star(
    inner_radius: float = 5.0,
    outer_radius: float = 10.0,
    n_points: int = 5,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns a star shape with alternating inner and outer radii.

    Args:
        inner_radius: radius of inner vertices.
        outer_radius: radius of outer vertices.
        n_points: number of star points.
        layer: layer spec.

    Notes:
        A star with `n_points` tips.
    """
    return cf.star(
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        n_points=n_points,
        layer=layer,
    )
