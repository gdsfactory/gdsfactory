import gdsfactory as gf
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="ring-double-bent")
def ring_double_bend_coupler(
    radius=5.0,
    gap=0.2,
    coupling_angle_coverage=70.0,
    bend="bend_circular_all_angle",
    length_x=0.6,
    length_y=0.6,
    cross_section_inner: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_outer: gf.cross_section.CrossSectionSpec = "strip",
):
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
    return cf.ring_double_bend_coupler(
        radius=radius,
        gap=gap,
        coupling_angle_coverage=coupling_angle_coverage,
        bend=bend,
        length_x=length_x,
        length_y=length_y,
        cross_section_inner=cross_section_inner,
        cross_section_outer=cross_section_outer,
        coupler_ring_bend="coupler_ring_bend",
        straight="straight",
    )
