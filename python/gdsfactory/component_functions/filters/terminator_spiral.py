"""filters.terminator_spiral: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
from gdsfactory.component_functions._geometry import transition_sweep
from gdsfactory.component_functions.tapers._helpers import at_width

__all__ = ["terminator_spiral"]


def terminator_spiral(
    separation: float = 3.0,
    width_tip: float = 0.2,
    number_of_loops: float = 1.0,
    npoints: int = 1000,
    min_bend_radius: float | None = 3.5,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Returns doped taper to terminate waveguides.

    Args:
        separation: separation between the loops.
        width_tip: width of the default cross-section at the end of the termination. Only used if cross_section_tip is not None.
        number_of_loops: number of loops in the spiral.
        npoints: points for the spiral.
        min_bend_radius: minimum bend radius for the spiral.
        cross_section: input cross-section, which the tip narrows to `width_tip`
            with its slab or cladding following.

    Notes:
        A termination wound into an Archimedean spiral that narrows linearly
        from `cross_section` at its outer end (`o1`) to `width_tip` at its
        centre. `min_bend_radius` defaults to the generic strip's minimum
        radius.
    """
    theta = np.linspace(0, number_of_loops * 2 * np.pi, int(npoints))
    r = (separation / 2) / np.pi * theta + min_bend_radius
    points = list(zip((r * np.sin(theta)).tolist(), (r * np.cos(theta)).tolist()))
    c = gf.Component("terminator_spiral")
    transition_sweep(
        c,
        points,
        at_width(cross_section, width_tip),
        cross_section,
        "linear",
        "sine",
        0,
        0,
        ports=(None, "o1"),
    )
    return c
