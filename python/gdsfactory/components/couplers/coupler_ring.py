import gdsfactory as gf
from gdsfactory.component_functions._geometry import add_clockwise
from gdsfactory.component_functions.couplers._helpers import snap2
from gdsfactory.component_functions.couplers.coupler import coupler_straight
from gdsfactory.component_functions.couplers.coupler90 import coupler90
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="coupler-ring")
def coupler_ring(
    gap=0.2,
    radius=10.0,
    length_x=4.0,
    length_extension=0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_bend: gf.cross_section.CrossSectionSpec = None,
    bend="bend_euler",
    straight="straight",
):
    """Coupler for ring.

    Args:
        gap: spacing between parallel coupled straight waveguides.
        radius: of the bends. Default is None, which uses the default radius of the cross_section.
        length_x: length of the parallel coupled straight waveguides.
        length_extension: straight length extension at the end of the coupler bottom ports.
        cross_section: cross_section spec.
        cross_section_bend: optional bend cross_section spec.
        bend: 90 degrees bend spec.
        straight: straight spec.

    ```text
          o2                              o3
          xx                              xx
          xx                             xx
           xx          length_x          x
            xx     ◄───────────────►    x
             xx                       xxx
               xx                   xxx
                xxx──────▲─────────xxx
                         │gap
                 o1──────▼─────────◄──────────────► o4
                                    length_extension
    ```

    Notes:
        A ring's coupling section: a bus on y=0 under two `coupler90`s, `length_x`
        apart, the left one mirrored. `o1`/`o4` are the bus ends, `o2`/`o3` the
        ring's two ends facing north. `length_extension` 0 means `3 + radius`;
        `cross_section_bend` is the bends' profile — `None` is the coupling
        section's, as gdsfactory9's — its bands surface as `e1`….
    """
    return cf.coupler_ring(
        gap=gap,
        radius=radius,
        length_x=length_x,
        length_extension=length_extension,
        cross_section=cross_section,
        cross_section_bend=cross_section_bend,
        bend=bend,
        straight=straight,
        coupler90="coupler90",
        coupler_straight="coupler_straight",
    )
