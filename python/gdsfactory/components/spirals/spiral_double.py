import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["spiral_double"]


@gf.cell
def _spiral_archimedean(
    min_bend_radius: float = 10.0,
    separation: float = 2.0,
    number_of_loops: float = 3.0,
    npoints: int = 1000,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    inner_bend: gt.ComponentSpecOrComponent | None = None,
) -> gf.Component:
    """Sweep a spiral arm, fitting parallel turns when given the central bend."""
    return cf._spiral_archimedean(
        min_bend_radius=min_bend_radius,
        separation=separation,
        number_of_loops=number_of_loops,
        npoints=npoints,
        cross_section=cross_section,
        inner_bend=inner_bend,
    )


@gf.cell
def spiral_double(
    min_bend_radius: float = 10.0,
    separation: float = 2.0,
    number_of_loops: float = 3.0,
    npoints: int = 1000,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    bend: gt.ComponentSpecOrComponent = "bend_circular",
) -> gf.Component:
    """Returns a spiral double (spiral in, and then out).

    Args:
        min_bend_radius: inner radius of the spiral.
        separation: minimum centre-to-centre distance between adjacent arms in um.
        number_of_loops: number of loops per spiral.
        npoints: target number of points along each arm.
        cross_section: cross-section to extrude the structure with.
        bend: factory for the bends in the middle of the double spiral.

    Notes:
        Two interleaved spirals joined by two 180-degree bends. Each
        semicircular turn starts with enough straight waveguide to clear
        the middle bends. Its pitch includes two extra grid units for
        rounding. The result is flat.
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
