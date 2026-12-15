import gdsfactory as gf
from gdsfactory.component_functions.bends.bend_euler import bend_euler
from gdsfactory.component_functions.couplers.coupler_ring import coupler_ring
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="ring-single")
def ring_single(
    gap=0.2,
    radius=10.0,
    length_x=4.0,
    length_y=0.6,
    length_extension=0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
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
    return cf.ring_single(
        gap=gap,
        radius=radius,
        length_x=length_x,
        length_y=length_y,
        length_extension=length_extension,
        cross_section=cross_section,
        bend=bend,
        straight=straight,
        coupler_ring=coupler_ring,
    )
