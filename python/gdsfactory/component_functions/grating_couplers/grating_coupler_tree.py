"""grating_couplers.grating_coupler_tree: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.routing as routing
import gdsfactory.typings as gt

__all__ = ["grating_coupler_tree"]


def grating_coupler_tree(
    n: int = 4,
    straight_spacing: float = 4.0,
    grating_coupler: gt.ComponentSpecOrComponent = "grating_coupler_elliptical_te",
    with_loopback: bool = False,
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    fanout_length: float = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    straight_array: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Array of straights connected with grating couplers.

    useful to align the 4 corners of the chip

    Args:
        n: number of gratings.
        straight_spacing: in um.
        grating_coupler: spec.
        with_loopback: adds loopback.
        bend: bend spec.
        fanout_length: in um.
        cross_section: cross_section function.

    Notes:
        An array of straights with a `graing_coupler` at each end: a
        `straight_array` given a south fiber array.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.get_cell(straight_array)(n=n, spacing=straight_spacing)
    return routing.add_fiber_array(
        component=c,
        grating_coupler=grating_coupler,
        with_loopback=with_loopback,
        bend=bend,
        fanout_length=fanout_length,
        cross_section=cross_section,
    )
