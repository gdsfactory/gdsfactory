import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["grating_coupler_tree"]


@gf.cell(symbol="grating-coupler-tree")
def grating_coupler_tree(
    n: int = 4,
    straight_spacing: float = 4.0,
    grating_coupler: gt.ComponentSpecOrComponent = "grating_coupler_elliptical_te",
    with_loopback: bool = False,
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    fanout_length: float = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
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
    return cf.grating_coupler_tree(
        n=n,
        straight_spacing=straight_spacing,
        grating_coupler=grating_coupler,
        with_loopback=with_loopback,
        bend=bend,
        fanout_length=fanout_length,
        cross_section=cross_section,
        straight_array="straight_array",
    )
