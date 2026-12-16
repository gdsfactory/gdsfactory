"""pcms.resolution_test_pattern: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["resolution_test_pattern"]


def resolution_test_pattern(
    radius: float = 50.0,
    n_spokes: int = 36,
    width: float = 1.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Radial Siemens star resolution test pattern.

    Creates a circle of alternating filled/empty pie-shaped wedges.
    The pattern is useful for evaluating lithographic resolution,
    as the feature size decreases toward the center.

    Args:
        radius: Outer radius of the star pattern in um.
        n_spokes: Total number of spokes (filled + empty). Must be even.
        width: Target outer edge width of each spoke in um (informational; actual angular width is 360/n_spokes degrees).
        layer: Layer specification for the filled wedges.

    Notes:
        A Siemens star: every other one of `n_spokes` wedges of a `radius`
        disk.
    """
    c = gf.Component("resolution_test_pattern")
    lay = get_layer(layer)
    step = 2 * np.pi / n_spokes
    for i in range(0, n_spokes, 2):
        angles = np.linspace(i * step, (i + 1) * step, 64)
        arc = list(
            zip((radius * np.cos(angles)).tolist(), (radius * np.sin(angles)).tolist())
        )
        c.add_polygon([(0.0, 0.0), *arc, (0.0, 0.0)], lay)
    return c
