"""rings.ring_double: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions._geometry import _coincide
from gdsfactory.component_functions.couplers.coupler_ring import coupler_ring
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip


def ring_double(
    gap=0.2,
    gap_top=0.0,
    gap_bot=0.0,
    radius=10.0,
    length_x=0.01,
    length_y=0.01,
    bend="bend_euler",
    length_extension=0.0,
    cross_section="strip",
    straight="straight",
    coupler_ring="coupler_ring",
    coupler_ring_top=None,
):
    """Returns a double bus ring.

    two couplers (ct: top, cb: bottom)
    connected with two vertical straights (sl: left, sr: right)

    Args:
        gap: gap between for coupler.
        gap_top: gap for the top coupler. Defaults to gap.
        gap_bot: gap for the bottom coupler. Defaults to gap.
        radius: for the bend and coupler.
        length_x: ring coupler length.
        length_y: vertical straight length.
        bend: 90 degrees bend spec.
        length_extension: straight length extension at the end of the coupler bottom ports.
        cross_section: cross_section spec.
        straight: straight spec.
        coupler_ring: ring coupler spec.
        coupler_ring_top: top ring coupler spec. Defaults to coupler_ring.

    ```text
           o2──────▲─────────o3
                   │gap_top
           xx──────▼─────────xxx
          xxx                   xxx
        xxx                       xxx
       xx                           xxx
       x                             xxx
      xx                              xx▲
      xx                              xx│length_y
      xx                              xx▼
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
        An add-drop ring: two `coupler_ring`s, the top one turned half round,
        joined by risers of `length_y`. `o1`/`o2` are the lower bus, `o3`/`o4` the
        upper (`o3` west). `gap_top`/`gap_bot` 0 mean `gap`.
    """
    cross_section = gf.get_cross_section(cross_section)
    gap_top = gap_top or gap
    gap_bot = gap_bot or gap
    length_extension = length_extension or 3.0 + radius
    c = gf.Component("ring_double")
    cb = c << gf.get_cell(coupler_ring)(
        gap=gap_bot,
        radius=radius,
        length_x=length_x,
        length_extension=length_extension,
        cross_section=cross_section,
        cross_section_bend=cross_section,
        bend=bend,
    )
    ct = c << gf.get_cell(coupler_ring_top or coupler_ring)(
        gap=gap_top,
        radius=radius,
        length_x=length_x,
        length_extension=length_extension,
        cross_section=cross_section,
        cross_section_bend=cross_section,
        bend=bend,
    )
    if length_y > 0:
        riser = gf.get_cell(straight)(length=length_y, cross_section=cross_section)
        sl = (c << riser).connect("o1", cb["o2"])
        sr = (c << riser).connect("o2", cb["o3"])
        ct.connect("o3", sl["o2"])
        # The right riser ends on the top coupler's `o2`: record that net too
        # (a second connect on a reference already in place moves nothing).
        if _coincide(sr["o1"], ct["o2"]):
            sr.connect("o1", ct["o2"])
    else:
        ct.connect("o3", cb["o2"])
        if _coincide(ct["o2"], cb["o3"]):
            ct.connect("o2", cb["o3"])
    c.add_port("o1", port=cb["o1"])
    c.add_port("o2", port=cb["o4"])
    c.add_port("o3", port=ct["o4"])
    c.add_port("o4", port=ct["o1"])
    return c
