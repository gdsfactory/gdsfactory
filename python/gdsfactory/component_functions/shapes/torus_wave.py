"""shapes.torus_wave: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["torus_wave"]


def torus_wave(
    inner_radius: float = 5.0,
    outer_radius: float = 10.0,
    amplitude: float = 0.5,
    n_oscillations: int = 8,
    in_phase: bool = True,
    angle_resolution: float = 1.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns a torus (full ring) with sinusoidal boundary modulation.

    Inner and outer boundaries oscillate sinusoidally. When in_phase=True,
    both boundaries are modulated in phase; when False, they are pi/2 out
    of phase.

    Args:
        inner_radius: mean inner radius.
        outer_radius: mean outer radius.
        amplitude: amplitude of boundary oscillation.
        n_oscillations: number of oscillations around the boundary.
        in_phase: if True, inner and outer modulations are in phase.
        angle_resolution: degrees per point.
        layer: layer spec.

    Notes:
        A torus whose edges wave `amplitude` in and out `n_oscillations` times,
        the inner in or out of phase with the outer.
    """
    n_points = int(np.round(360.0 / angle_resolution)) + 1
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=True)
    r_outer = outer_radius + amplitude * np.sin(n_oscillations * theta)
    r_inner = inner_radius + amplitude * np.sin(
        n_oscillations * theta + (0 if in_phase else np.pi / 2)
    )
    x = np.concatenate([r_outer * np.cos(theta), r_inner[::-1] * np.cos(theta[::-1])])
    y = np.concatenate([r_outer * np.sin(theta), r_inner[::-1] * np.sin(theta[::-1])])
    c = gf.Component("torus_wave")
    c.add_polygon(list(zip(x.tolist(), y.tolist())), get_layer(layer))
    return c
