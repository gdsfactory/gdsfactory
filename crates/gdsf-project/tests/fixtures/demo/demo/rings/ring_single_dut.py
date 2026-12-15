import gdsfactory as gf
from gdsfactory.component_functions.bends.bend_euler import bend_euler
from gdsfactory.component_functions.couplers.coupler_ring import coupler_ring
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="ring-single")
def ring_single_dut(
    component="straight",
    gap=0.2,
    length_x=4.0,
    length_y=0.0,
    radius=10.0,
    coupler="coupler_ring",
    bend="bend_euler",
    with_component=True,
    port_name="o1",
    length_extension=None,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
    """Single bus ring made of two couplers (ct: top, cb: bottom) connected.

    with two vertical straights (wyl: left, wyr: right) (Component Under Test) in
    the middle to extract loss from quality factor.

    Args:
        component: device under test.
        gap: in um.
        length_x: in um.
        length_y: in um.
        radius: in um. Default is None, which uses the default radius of the cross_section.
        coupler: coupler function.
        bend: bend function.
        with_component: True adds component. False adds waveguide.
        port_name: for component input.
        length_extension: optional length extension for the coupler bottom ports.
        cross_section:

    Args:
        with_component: if False changes component for just a straight.

          bl-wt-br
          |      | length_y
          wl     component
          |      |
         --==cb==-- gap

          length_x

    Notes:
        A `ring_single` with a device in its right side: `component` by default a
        10 um straight (with `with_component` False, a second side straight).
    """
    return cf.ring_single_dut(
        component=component,
        gap=gap,
        length_x=length_x,
        length_y=length_y,
        radius=radius,
        coupler=coupler,
        bend=bend,
        with_component=with_component,
        port_name=port_name,
        length_extension=length_extension,
        cross_section=cross_section,
        straight="straight",
    )
