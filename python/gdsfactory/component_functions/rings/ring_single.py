"""rings.ring_single: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.bends.bend_euler import bend_euler
from gdsfactory.component_functions.couplers.coupler_ring import coupler_ring
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip


def ring_single(
    gap=0.2,
    radius=10.0,
    length_x=4.0,
    length_y=0.6,
    length_extension=0.0,
    cross_section="strip",
    bend="bend_euler",
    straight="straight",
    coupler_ring="coupler_ring",
):
    """Returns a single ring resonator with a directional coupler.

    This component creates a ring resonator that consists of:
    - A directional coupler (cb) at the bottom
    - Two vertical straights (sl, sr) on the left and right sides
    - Two bends (bl, br) connecting the vertical straights
    - A horizontal straight (st) at the top

    The ring resonator is commonly used in photonic integrated circuits for:
    - Wavelength filtering
    - Optical modulation
    - Sensing applications
    - Optical switching

    Args:
        gap: Gap between the ring and the straight waveguide in the coupler (μm).
        radius: Radius of the ring bends (μm). If None, it will use the radius from the cross section.
        length_x: Length of the horizontal straight section (μm).
        length_y: Length of the vertical straight sections (μm).
        length_extension: straight length extension at the end of the coupler bottom ports.
        cross_section: Cross section spec for all waveguides. Default is "strip".
        bend: Component spec for the 90-degree bends. Default is "bend_euler".
        straight: Component spec for the straight waveguides. Default is "straight".
        coupler_ring: Component spec for the ring coupler. Default is "coupler_ring".

    Returns:
        Component: A gdsfactory Component containing the ring resonator with:
            - Two ports: "o1" (input) and "o2" (through)
            - All waveguide sections properly connected
            - Cross section applied to all waveguides

    Raises:
        ValueError: If length_x or length_y is negative.

    ```text
                    xxxxxxxxxxxxx
                xxxxx           xxxx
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
                 o1──────▼─────────o2◄──────────────►
                                     length_extension
    ```

    Notes:
        An all-pass ring: a `coupler_ring` closed by two bends, risers of
        `length_y` and a top straight of `length_x`. Ports `o1`/`o2` are the bus.

        `bend`, `straight` and `coupler_ring` are the specs the ring is built from, as
        gdsfactory9's: a called-out PDK hands a `bend` it has already built (e.g. the
        `p=0` circular Euler bend cspdk's `ring_single` passes), so the geometry is the
        caller's answer rather than this cell's own default.
    """
    cross_section = gf.get_cross_section(cross_section)
    if length_x < 0 or length_y < 0:
        raise ValueError("length_x and length_y must be >= 0")
    length_extension = length_extension or 3.0 + radius
    c = gf.Component("ring_single")
    cb = c << gf.get_component(
        coupler_ring,
        gap=gap,
        radius=radius,
        length_x=length_x,
        length_extension=length_extension,
        cross_section=cross_section,
        cross_section_bend=cross_section,
        bend=bend,
        straight=straight,
    )
    _bend = gf.get_component(bend, radius=radius, cross_section=cross_section)
    bl = c << _bend
    br = c << _bend
    # Up the left riser, round the top, and down the right riser onto the
    # coupler's other end; a zero length leaves its straight out.
    left = cb["o2"]
    if length_y > 0:
        riser = gf.get_component(straight, length=length_y, cross_section=cross_section)
        sl = (c << riser).connect("o1", left)
        left = sl["o2"]
    bl.connect("o2", left)
    top = bl["o1"]
    if length_x > 0:
        st = (
            c
            << gf.get_component(straight, length=length_x, cross_section=cross_section)
        ).connect("o2", top)
        top = st["o1"]
    br.connect("o2", top)
    if length_y > 0:
        (c << riser).connect("o1", br["o1"]).connect("o2", cb["o3"])
    else:
        br.connect("o1", cb["o3"])
    c.add_port("o1", port=cb["o1"])
    c.add_port("o2", port=cb["o4"])
    return c
