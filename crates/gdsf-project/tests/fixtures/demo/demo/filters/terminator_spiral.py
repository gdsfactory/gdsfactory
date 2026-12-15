import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions._geometry import transition_sweep
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell
def terminator_spiral(
    separation=3.0,
    width_tip=0.2,
    number_of_loops=1.0,
    npoints=1000,
    min_bend_radius=3.5,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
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
    return cf.terminator_spiral(
        separation=separation,
        width_tip=width_tip,
        number_of_loops=number_of_loops,
        npoints=npoints,
        min_bend_radius=min_bend_radius,
        cross_section=cross_section,
    )
