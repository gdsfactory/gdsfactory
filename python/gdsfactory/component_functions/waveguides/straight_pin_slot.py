"""waveguides.straight_pin_slot: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.xsections import pn

__all__ = ["straight_pin_slot", "straight_pn_slot"]


def straight_pin_slot(
    length: float = 500.0,
    cross_section: gf.cross_section.CrossSectionSpec = "pin",
    via_stack: gt.ComponentSpecOrComponent = "via_stack_m1_mtop",
    via_stack_width: float = 10.0,
    via_stack_slab: gt.ComponentSpecOrComponent = "via_stack_slab_m1_horizontal",
    via_stack_slab_top: gt.ComponentSpecOrComponent | None = None,
    via_stack_slab_bot: gt.ComponentSpecOrComponent | None = None,
    via_stack_slab_width: float | None = None,
    via_stack_spacing: float = 3.0,
    via_stack_slab_spacing: float = 2.0,
    taper: gt.ComponentSpecOrComponent = "taper_strip_to_ridge",
    width: float | None = None,
    *,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns a PIN straight waveguide with slotted via.

    <https://doi.org/10.1364/OE.26.029983>

    500um length for PI phase shift
    <https://ieeexplore.ieee.org/document/8268112>

    to go beyond 2PI, you will need at least 1mm
    <https://ieeexplore.ieee.org/document/8853396/>

    Args:
        length: of the waveguide.
        cross_section: for the waveguide.
        via_stack: for via_stacking the metal.
        via_stack_width: in um.
        via_stack_slab: function for the component via_stacking the slab.
        via_stack_slab_top: Optional, defaults to via_stack_slab.
        via_stack_slab_bot: Optional, defaults to via_stack_slab.
        via_stack_slab_width: defaults to via_stack_width.
        via_stack_spacing: spacing between via_stacks.
        via_stack_slab_spacing: spacing between via_stacks slabs.
        taper: optional taper.
        width: width of the waveguide. If None, it will use the width of the cross_section.

    Notes:
        A PIN straight with slotted via (gdsfactory9's `straight_pin_slot`): a
        `straight` on the `pin` profile between two tapers, with an M1-MTOP
        `via_stack` above and below and a horizontal-slot slab stack between.
    """
    if width is not None:
        from gdsfactory.cross_section import with_width

        cross_section = with_width(gf.get_cross_section(cross_section), width)
    c = gf.Component("straight_pin_slot")
    taper_component = gf.get_component(taper)
    length -= 2 * taper_component.xsize
    wg = c << gf.get_cell(straight)(length=length, cross_section=cross_section)
    t1 = (c << taper_component).connect("o2", wg["o1"])
    c.add_port("o1", port=t1["o1"])
    t2 = (c << taper_component).mirror()
    t2.connect("o2", wg["o2"])
    c.add_port("o2", port=t2["o1"])
    via_stack_slab_width = via_stack_slab_width or via_stack_width
    if via_stack:
        via = gf.get_component(via_stack, size=(length, via_stack_width))
        via_top = c << via
        via_bot = c << via
        via_top.x = wg.x
        via_bot.x = wg.x
        via_top.ymin = via_stack_spacing / 2
        via_bot.ymax = -via_stack_spacing / 2
        c.add_ports(via_bot.ports, prefix="bot_")
        c.add_ports(via_top.ports, prefix="top_")
        c.add_pin("bot", ["bot_e1", "bot_e2", "bot_e3", "bot_e4"])
        c.add_pin("top", ["top_e1", "top_e2", "top_e3", "top_e4"])
    slab_top = gf.get_component(
        via_stack_slab_top or via_stack_slab, size=(length, via_stack_slab_width)
    )
    slab_bot = gf.get_component(
        via_stack_slab_bot or via_stack_slab, size=(length, via_stack_slab_width)
    )
    slot_top = c << slab_top
    slot_top.x = wg.x
    slot_top.ymin = via_stack_slab_spacing / 2
    slot_bot = c << slab_bot
    slot_bot.x = wg.x
    slot_bot.ymax = -via_stack_slab_spacing / 2
    return c


def straight_pn_slot(
    length: float = 500.0,
    via_stack: gt.ComponentSpecOrComponent = "via_stack_m1_mtop",
    via_stack_width: float = 10.0,
    via_stack_slab: gt.ComponentSpecOrComponent = "via_stack_slab_m1_horizontal",
    via_stack_slab_width: float | None = None,
    via_stack_spacing: float = 3.0,
    via_stack_slab_spacing: float = 2.0,
    taper: gt.ComponentSpecOrComponent = "taper_strip_to_ridge",
    *,
    straight_pin_slot: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """`straight_pin_slot` on the `pn` profile (gdsfactory9's alias).

    Args:
        length: of the waveguide.
        via_stack: for via_stacking the metal.
        via_stack_width: in um.
        via_stack_slab: function for the component via_stacking the slab.
        via_stack_slab_width: defaults to via_stack_width.
        via_stack_spacing: spacing between via_stacks.
        via_stack_slab_spacing: spacing between via_stacks slabs.
        taper: optional taper.
    """
    c = gf.Component("straight_pn_slot")
    c.add_ports(
        (
            c
            << gf.get_cell(straight_pin_slot)(
                length=length,
                cross_section=pn(),
                via_stack=via_stack,
                via_stack_width=via_stack_width,
                via_stack_slab=via_stack_slab,
                via_stack_slab_width=via_stack_slab_width,
                via_stack_spacing=via_stack_spacing,
                via_stack_slab_spacing=via_stack_slab_spacing,
                taper=taper,
            )
        ).ports
    )
    c.add_pin("bot", ["bot_e1", "bot_e2", "bot_e3", "bot_e4"])
    c.add_pin("top", ["top_e1", "top_e2", "top_e3", "top_e4"])
    return c
