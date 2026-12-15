import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.bends.bend_circular import bend_circular
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell
def _spiral_archimedean(
    min_bend_radius=10.0,
    separation=2.0,
    number_of_loops=3.0,
    npoints=1000,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
    return cf._spiral_archimedean(
        min_bend_radius=min_bend_radius,
        separation=separation,
        number_of_loops=number_of_loops,
        npoints=npoints,
        cross_section=cross_section,
    )


@gf.cell
def spiral_double(
    min_bend_radius=10.0,
    separation=2.0,
    number_of_loops=3.0,
    npoints=1000,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    bend="bend_circular",
):
    """Returns a spiral double (spiral in, and then out).

    Args:
        min_bend_radius: inner radius of the spiral.
        separation: separation between the loops.
        number_of_loops: number of loops per spiral.
        npoints: points for the spiral.
        cross_section: cross-section to extrude the structure with.
        bend: factory for the bends in the middle of the double spiral.

    Notes:
        Two Archimedean spirals joined by two 180-degree circular bends.
        gdsfactory9 flattens the result; the flatten only changes the hierarchy.
    """
    return cf.spiral_double(
        min_bend_radius=min_bend_radius,
        separation=separation,
        number_of_loops=number_of_loops,
        npoints=npoints,
        cross_section=cross_section,
        bend=bend,
        _spiral_archimedean="_spiral_archimedean",
    )
