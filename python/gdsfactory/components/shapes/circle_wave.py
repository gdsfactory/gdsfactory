import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["circle_wave"]


@gf.cell
def circle_wave(
    radius: float = 10.0,
    amplitude: float = 1.0,
    n_oscillations: int = 8,
    angle_resolution: float = 1.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns a circle with a sinusoidal boundary variation.

    The boundary radius varies as r(theta) = radius + amplitude * sin(n * theta).

    Args:
        radius: mean radius.
        amplitude: amplitude of sinusoidal modulation.
        n_oscillations: number of oscillations around the boundary.
        angle_resolution: degrees per point.
        layer: layer spec.

    Notes:
        A circle whose radius ripples `n_oscillations` times around it.
    """
    return cf.circle_wave(
        radius=radius,
        amplitude=amplitude,
        n_oscillations=n_oscillations,
        angle_resolution=angle_resolution,
        layer=layer,
    )
