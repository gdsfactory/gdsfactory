import gdsfactory as gf
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.tapers.taper_cross_section import (
    taper_cross_section,
)
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell
def terminator(
    length=50.0,
    tapered_width=0.2,
    doping_layers=("NPP",),
    doping_offset=1.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_input: gf.cross_section.CrossSectionSpec = None,
    cross_section_tip: gf.cross_section.CrossSectionSpec = None,
):
    """Returns doped taper to terminate waveguides.

    Args:
        length: distance between input and narrow tapered end.
        tapered_width: width of the default cross-section at the end of the termination. Only used if cross_section_tip is not None.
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
    return cf.terminator(
        length=length,
        tapered_width=tapered_width,
        doping_layers=doping_layers,
        doping_offset=doping_offset,
        cross_section=cross_section,
        cross_section_input=cross_section_input,
        cross_section_tip=cross_section_tip,
        taper_cross_section="taper_cross_section",
    )
