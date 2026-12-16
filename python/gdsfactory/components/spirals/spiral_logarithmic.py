import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["spiral_logarithmic"]


@gf.cell
def spiral_logarithmic(
    width: float = 0.5,
    n_turns: int = 4,
    a: float = 1.0,
    b: float = 0.1,
    angle_resolution: float = 2.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns a logarithmic spiral: r = a * exp(b * theta).

    Args:
        width: width of the spiral trace.
        n_turns: number of turns.
        a: initial radius scaling factor.
        b: growth rate.
        angle_resolution: degrees per point.
        layer: layer spec.

    Notes:
        A logarithmic spiral, `r = a exp(b theta)`, of `n_turns`.
    """
    return cf.spiral_logarithmic(
        width=width,
        n_turns=n_turns,
        a=a,
        b=b,
        angle_resolution=angle_resolution,
        layer=layer,
    )
