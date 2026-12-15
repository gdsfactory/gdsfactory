"""waveguides.straight_pin: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.xsections import pn

__all__ = ["straight_pin", "straight_pn"]


def straight_pin(
    length: float = 500.0,
    cross_section: gf.cross_section.CrossSectionSpec = "pin",
    via_stack: gt.ComponentSpecOrComponent = "via_stack_slab_m3",
    via_stack_width: float = 10.0,
    via_stack_spacing: float = 2.0,
    taper: gt.ComponentSpecOrComponent = "taper_strip_to_ridge",
    *,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns rib waveguide with doping and via_stacks used for PN and PIN modulators.

    For PIN:
    <https://doi.org/10.1364/OE.26.029983>

    500um length for PI phase shift
    <https://ieeexplore.ieee.org/document/8268112>

    to go beyond 2PI, you will need at least 1mm
    <https://ieeexplore.ieee.org/document/8853396/>

    For PN:
    Typical lengths in practice are 2-5mm depending on doping,engineering and application:
    <https://opg.optica.org/oe/fulltext.cfm?uri=oe-21-25-30350&id=275107>
    <https://opg.optica.org/oe/fulltext.cfm?uri=oe-20-11-12014&id=233271>

    Args:
        length: of the waveguide.
        cross_section: for the waveguide.
        via_stack: for the via_stacks.
        via_stack_width: width of the via_stack.
        via_stack_spacing: spacing between via_stacks.
        taper: optional taper.

    Notes:
        A rib PIN phase shifter (gdsfactory9's `straight_pin`): a `straight` on
        the `pin` profile between two tapers, with a `via_stack` on the M1-M3
        stack above and below (`top_`/`bot_` ports). gdsfactory9 takes the
        cross-section, via stack and taper as specs.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("straight_pin")
    taper_component = gf.get_component(taper)
    length -= 2 * taper_component.xsize
    wg = c << gf.get_cell(straight)(length=length, cross_section=cross_section)
    t1 = (c << taper_component).connect("o2", wg["o1"])
    c.add_port("o1", port=t1["o1"])
    t2 = (c << taper_component).mirror()
    t2.connect("o2", wg["o2"])
    c.add_port("o2", port=t2["o1"])
    via = gf.get_component(via_stack, size=(length, via_stack_width))
    via_top = c << via
    via_bot = c << via
    via_top.xmin = wg.xmin
    via_bot.xmin = wg.xmin
    via_top.ymin = via_stack_spacing / 2
    via_bot.ymax = -via_stack_spacing / 2
    c.add_ports(via_bot.ports, prefix="bot_")
    c.add_ports(via_top.ports, prefix="top_")
    c.add_pin("bot", ["bot_e1", "bot_e2", "bot_e3", "bot_e4"])
    c.add_pin("top", ["top_e1", "top_e2", "top_e3", "top_e4"])
    return c


def straight_pn(
    length: float = 2000.0,
    via_stack: gt.ComponentSpecOrComponent = "via_stack_slab_m3",
    via_stack_width: float = 10.0,
    via_stack_spacing: float = 2.0,
    taper: gt.ComponentSpecOrComponent = "taper_strip_to_ridge",
    *,
    straight_pin: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """`straight_pin` on the `pn` profile (gdsfactory9's alias).

    Args:
        length: of the waveguide.
        via_stack: for the via_stacks.
        via_stack_width: width of the via_stack.
        via_stack_spacing: spacing between via_stacks.
        taper: optional taper.
    """
    c = gf.Component("straight_pn")
    c.add_ports(
        (
            c
            << gf.get_cell(straight_pin)(
                length=length,
                cross_section=pn(),
                via_stack=via_stack,
                via_stack_width=via_stack_width,
                via_stack_spacing=via_stack_spacing,
                taper=taper,
            )
        ).ports
    )
    c.add_pin("bot", ["bot_e1", "bot_e2", "bot_e3", "bot_e4"])
    c.add_pin("top", ["top_e1", "top_e2", "top_e3", "top_e4"])
    return c
