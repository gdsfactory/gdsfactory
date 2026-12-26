"""couplers.coupler_ring: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import add_clockwise
from gdsfactory.component_functions.couplers._helpers import snap2

__all__ = ["coupler_ring"]


def coupler_ring(
    gap: float = 0.2,
    radius: float | None = 10.0,
    length_x: float = 4.0,
    length_extension: float | None = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_bend: gf.cross_section.CrossSectionSpec | None = None,
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    straight: gt.ComponentSpecOrComponent = "straight",
    *,
    coupler90: gt.ComponentSpecOrComponent,
    coupler_straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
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
    # gdsfactory's `None` means the coupling section's own profile; a captured
    # generic one here is what left the bends at 0.5 um against a 0.45 um bus.
    #
    cross_section = gf.get_cross_section(cross_section)
    cross_section_bend = cross_section_bend or cross_section
    length_extension = length_extension or 3.0 + radius
    gap = snap2(gap)
    c = gf.Component("coupler_ring")
    quarter = gf.get_cell(coupler90)(
        gap=gap,
        radius=radius,
        length_straight=length_extension,
        cross_section=cross_section,
        cross_section_bend=cross_section_bend,
        bend=bend,
        straight=straight,
    )
    left = c << quarter
    right = c << quarter
    middle = c << gf.get_cell(coupler_straight)(
        gap=gap, length=length_x, cross_section=cross_section
    )
    # The straight joins the right quarter from the west; the left quarter is
    # connected mirrored, so it turns the other way.
    middle.connect("o4", right["o1"])
    left.connect("o2", middle["o2"], mirror=True)
    c.add_port("o1", port=left["o4"], keep_mirror=True)
    c.add_port("o2", port=left["o3"], keep_mirror=True)
    c.add_port("o3", port=right["o3"], keep_mirror=True)
    c.add_port("o4", port=right["o4"], keep_mirror=True)
    electrical = [
        port for ref in (left, right) for port in ref.ports if port.name.startswith("e")
    ]
    add_clockwise(c, electrical, prefix="e")
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
