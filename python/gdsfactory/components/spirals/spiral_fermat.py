import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["spiral_fermat"]


@gf.cell
def spiral_fermat(
    width: float = 1.0,
    n_turns: int = 5,
    a: float = 5.0,
    angle_resolution: float = 2.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns a Fermat spiral: r = a * sqrt(theta).

    Args:
        width: width of the spiral trace.
        n_turns: number of turns.
        a: scaling factor.
        angle_resolution: degrees per point.
        layer: layer spec.

    Notes:
        A Fermat spiral, `r = a sqrt(theta)`, of `n_turns`.
    """
    return cf.spiral_fermat(
        width=width,
        n_turns=n_turns,
        a=a,
        angle_resolution=angle_resolution,
        layer=layer,
    )
