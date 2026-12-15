import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["ring_single_dut"]


@gf.cell(symbol="ring-single")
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
