"""rings.ring_double_bend_coupler: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.tapers._helpers import core

__all__ = ["ring_double_bend_coupler"]


def ring_double_bend_coupler(
    radius: float = 5.0,
    gap: float = 0.2,
    coupling_angle_coverage: float = 70.0,
    bend: gt.ComponentSpecOrComponent = "bend_circular_all_angle",
    length_x: float = 0.6,
    length_y: float = 0.6,
    cross_section_inner: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_outer: gf.cross_section.CrossSectionSpec = "strip",
    *,
    coupler_ring_bend: gt.ComponentSpecOrComponent,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns ring with double curved couplers.

    Args:
        radius: um.
        gap: um.
        coupling_angle_coverage: degrees.
        bend: for bend.
        length_x: horizontal straight length.
        length_y: vertical straight length.
        cross_section_inner: spec inner bend.
        cross_section_outer: spec outer bend.

    Notes:
        A ring with two curved couplers: two `coupler_ring_bend`s closed by
        `length_y` straights. Ports `o1`/`o2` at the left, `o3`/`o4` at the right.
    """
    cross_section_inner = gf.get_cross_section(cross_section_inner)
    cross_section_outer = gf.get_cross_section(cross_section_outer)
    c = gf.Component("ring_double_bend_coupler")
    half_ring = gf.get_cell(coupler_ring_bend)(
        radius=radius,
        coupler_gap=gap,
        coupling_angle_coverage=coupling_angle_coverage,
        length_x=length_x,
        cross_section_inner=cross_section_inner,
        cross_section_outer=cross_section_outer,
        bend=bend,
    )
    half_height = (
        radius
        + core(cross_section_inner)[1] / 2
        + gap
        + core(cross_section_outer)[1]
        + length_y / 2
    )
    if half_ring.ysize > half_height:
        raise ValueError(
            "The coupling_angle_coverage is too large for the given bend radius: the coupling waveguides will overlap."
        )

    cb = c << half_ring
    ct = c << half_ring
    sy = gf.get_cell(straight)(length=length_y, cross_section=cross_section_inner)
    sl = c << sy
    sr = c << sy

    sl.connect("o1", cb["o2"])
    ct.connect("o3", sl["o2"])
    sr.connect("o1", ct["o2"])
    cb.connect("o3", sr["o2"])

    c.add_port("o1", port=cb["o1"])
    c.add_port("o2", port=ct["o4"])
    c.add_port("o3", port=ct["o1"])
    c.add_port("o4", port=cb["o4"])
    c.flatten()
    return c
