"""rings.ring_single_dut: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import _coincide

__all__ = ["ring_single_dut"]


def ring_single_dut(
    component: gt.ComponentSpecOrComponent = "straight",
    gap: float = 0.2,
    length_x: float = 4.0,
    length_y: float = 0.0,
    radius: float | None = 10.0,
    coupler: gt.ComponentSpecOrComponent = "coupler_ring",
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    with_component: bool = True,
    port_name: str = "o1",
    length_extension: float | None = None,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("ring_single_dut")
    device = gf.get_cell(component)(cross_section=cross_section)
    side = gf.get_cell(straight)(
        length=length_y + device.xsize, cross_section=cross_section
    )
    bend_component = gf.get_cell(bend)(radius=radius, cross_section=cross_section)
    cb = c << gf.get_cell(coupler)(
        gap=gap,
        length_x=length_x,
        radius=radius,
        length_extension=length_extension,
        cross_section=cross_section,
        cross_section_bend=cross_section,
    )
    wl = c << side
    dut = c << (device if with_component else side)
    bl = c << bend_component
    br = c << bend_component
    wt = c << gf.get_cell(straight)(length=length_x, cross_section=cross_section)
    wl.connect("o2", cb["o2"])
    bl.connect("o2", wl["o1"])
    wt.connect("o1", bl["o1"])
    br.connect("o2", wt["o2"])
    dut.connect(port_name, br["o1"])
    # With `length_y` 0 the device's other end lands on the coupler's `o3`:
    # record that net too (a second connect on a reference already in place
    # moves nothing). Otherwise the ring is open and nothing is recorded.
    closing = [
        p.name for p in dut.ports if p.name != port_name and _coincide(p, cb["o3"])
    ]
    if closing:
        dut.connect(closing[0], cb["o3"])
    c.add_port("o1", port=cb["o1"])
    c.add_port("o2", port=cb["o4"])
    return c
