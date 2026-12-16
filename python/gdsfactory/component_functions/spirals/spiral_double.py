"""spirals.spiral_double: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry

__all__ = ["spiral_double"]


def _spiral_archimedean(
    min_bend_radius: float = 10.0,
    separation: float = 2.0,
    number_of_loops: float = 3.0,
    npoints: int = 1000,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """The `spiral_archimedean` centre line, swept (`spiral_double`'s path)."""
    cross_section = gf.get_cross_section(cross_section)
    theta = np.linspace(0, number_of_loops * 2 * np.pi, int(npoints))
    radius = separation / np.pi * theta + min_bend_radius
    points = [
        (float(r * np.sin(t)), float(r * np.cos(t))) for r, t in zip(radius, theta)
    ]
    c = gf.Component("_spiral_archimedean")
    geometry.sweep(c, points, cross_section, 0, 0)
    return c


def spiral_double(
    min_bend_radius: float = 10.0,
    separation: float = 2.0,
    number_of_loops: float = 3.0,
    npoints: int = 1000,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    bend: gt.ComponentSpecOrComponent = "bend_circular",
    *,
    _spiral_archimedean: gt.ComponentSpecOrComponent,
) -> gf.Component:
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("spiral_double")
    bend_component = gf.get_component(
        bend, radius=min_bend_radius / 2, angle=180.0, cross_section=cross_section
    )
    bend1 = c << bend_component
    bend2 = (c << bend_component).connect("o2", bend1["o1"], mirror=True)
    spiral = gf.get_cell(_spiral_archimedean)(
        min_bend_radius=min_bend_radius,
        separation=separation,
        number_of_loops=number_of_loops,
        npoints=npoints,
        cross_section=cross_section,
    )
    spiral1 = c << spiral
    spiral2 = (c << spiral).mirror()
    spiral2.connect("o1", bend2["o1"])
    spiral1.connect("o1", bend1["o2"], mirror=True)
    c.add_port("o1", port=spiral1["o2"])
    c.add_port("o2", port=spiral2["o2"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
