"""filters.terminator: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.tapers._helpers import at_width

__all__ = ["terminator"]


def terminator(
    length: float | None = 50.0,
    tapered_width: float = 0.2,
    doping_layers: tuple[str] = ("NPP",),
    doping_offset: float = 1.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_input: gf.cross_section.CrossSectionSpec | None = None,
    cross_section_tip: gf.cross_section.CrossSectionSpec | None = None,
    *,
    taper_cross_section: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns doped taper to terminate waveguides.

    Args:
        length: distance between input and narrow tapered end.
        tapered_width: width of the tip, on the input cross-section. Only used if cross_section_tip is None.
        doping_layers: doping layers to superimpose on the taper. Default N++.
        doping_offset: offset of the doping layer beyond the bbox
        cross_section:
        cross_section_input: input cross-section.
        cross_section_tip: cross-section at the end of the termination.

    Notes:
        A waveguide termination: a `taper_cross_section` from `cross_section`
        (or `cross_section_input`) down to `tapered_width` (or `cross_section_tip`),
        under a doping rectangle on each of `doping_layers` `doping_offset` wider on
        each side.
    """
    c = gf.Component("terminator")
    cross_section1 = (
        cross_section if cross_section_input is None else cross_section_input
    )
    cross_section2 = (
        at_width(cross_section1, tapered_width)
        if cross_section_tip is None
        else cross_section_tip
    )
    taper = c << gf.get_cell(taper_cross_section)(
        cross_section1=cross_section1, cross_section2=cross_section2, length=length
    )
    for doping_layer in doping_layers:
        c.add_rectangle(
            get_layer(doping_layer),
            taper.xmin,
            taper.ymin - doping_offset,
            taper.xmax,
            taper.ymax + doping_offset,
        )
    c.add_port("o1", port=taper["o1"])
    return c
