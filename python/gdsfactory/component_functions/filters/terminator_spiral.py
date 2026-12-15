"""filters.terminator_spiral: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import numpy as np

from gdsfactory.component_functions._geometry import transition_sweep
from gdsfactory.component_functions.xsections import strip


def terminator_spiral(
    separation=3.0,
    width_tip=0.2,
    number_of_loops=1.0,
    npoints=1000,
    min_bend_radius=3.5,
    cross_section="strip",
):
    """Returns doped taper to terminate waveguides.

    Args:
        separation: separation between the loops.
        width_tip: width of the default cross-section at the end of the termination. Only used if cross_section_tip is not None.
        number_of_loops: number of loops in the spiral.
        npoints: points for the spiral.
        min_bend_radius: minimum bend radius for the spiral.
        cross_section: input cross-section.

    Notes:
        A termination wound into an Archimedean spiral that narrows linearly
        from `cross_section` at its outer end (`o1`) to `width_tip` at its
        centre. `min_bend_radius` defaults to the generic strip's minimum
        radius.
    """
    cross_section = gf.get_cross_section(cross_section)
    theta = np.linspace(0, number_of_loops * 2 * np.pi, int(npoints))
    r = (separation / 2) / np.pi * theta + min_bend_radius
    points = list(zip((r * np.sin(theta)).tolist(), (r * np.cos(theta)).tolist()))
    c = gf.Component("terminator_spiral")
    transition_sweep(
        c,
        points,
        strip(width=width_tip),
        cross_section,
        "linear",
        "sine",
        0,
        0,
        ports=(None, "o1"),
    )
    return c
