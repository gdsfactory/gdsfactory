"""couplers.coupler: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import add_guide_port
from gdsfactory.component_functions.tapers._helpers import core

__all__ = ["coupler", "coupler_straight", "coupler_symmetric"]


def coupler_straight(
    length: float = 10.0,
    gap: float = 0.27,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Coupler_straight with two parallel straights.

    Args:
        length: of straight.
        gap: between straights.
        cross_section: specification (CrossSection, string or dict).

    ```text
        o2──────▲─────────o3
                │gap
        o1──────▼─────────o4
    ```

    Notes:
        Two parallel straights `gap` apart: the lower on y=0, ports `o1` (lower
        west), `o2` (upper west), `o3` (upper east), `o4` (lower east).
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("coupler_straight")
    _, width = core(cross_section)
    wg = gf.get_cell(straight)(length=length, cross_section=cross_section)
    top = c << wg
    bot = c << wg
    top.movey(width + gap)
    add_guide_port(c, "o1", bot["o1"])
    add_guide_port(c, "o2", top["o1"])
    add_guide_port(c, "o4", bot["o2"])
    add_guide_port(c, "o3", top["o2"])
    return c


def coupler_symmetric(
    bend: gt.ComponentSpecOrComponent = "bend_s",
    gap: float = 0.234,
    dy: float = 4.0,
    dx: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    allow_min_radius_violation: bool = False,
) -> gf.Component:
    r"""Two coupled straights with bends.

    Args:
        bend: bend spec.
        gap: in um.
        dy: port to port vertical spacing.
        dx: bend length in x direction.
        cross_section: section.
        allow_min_radius_violation: if True does not check for min bend radius.

    ```text
                       dx
                    |-----|
                       ___ o3
                      /       |
             o2 _____/        |
                              |
             o1 _____         |  dy
                     \        |
                      \___    |
                           o4
    ```

    Notes:
        Two Bezier S-bends fanning out from `gap` apart at x=0 to `dy` apart at
        x=`dx`, symmetric about y=0.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("coupler_symmetric")
    _, width = core(cross_section)
    y = (width + gap) / 2
    bend_component = gf.get_cell(bend)(
        size=(dx, (dy - gap - width) / 2),
        cross_section=cross_section,
        allow_min_radius_violation=allow_min_radius_violation,
    )
    top = c << bend_component
    bot = c << bend_component
    bot.mirror_y()
    top.movey(y)
    bot.movey(-y)
    c.add_port("o1", port=bot["o1"])
    c.add_port("o2", port=top["o1"])
    c.add_port("o3", port=top["o2"])
    c.add_port("o4", port=bot["o2"])
    if "length" in bend_component.info:
        c.info["length"] = bend_component.info["length"]
    if "min_bend_radius" in bend_component.info:
        c.info["min_bend_radius"] = bend_component.info["min_bend_radius"]
    return c


def coupler(
    gap: float = 0.236,
    length: float = 20.0,
    dy: float = 4.0,
    dx: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    allow_min_radius_violation: bool = False,
    bend: gt.ComponentSpecOrComponent = "bend_s",
    *,
    coupler_straight: gt.ComponentSpecOrComponent,
    coupler_symmetric: gt.ComponentSpecOrComponent,
) -> gf.Component:
    r"""Symmetric coupler.

    Args:
        gap: between straights in um.
        length: of coupling region in um.
        dy: port to port vertical spacing in um.
        dx: length of bend in x direction in um.
        cross_section: spec (CrossSection, string or dict).
        allow_min_radius_violation: if True does not check for min bend radius.
        bend: input and output sbend components.

    ```text
               dx                                 dx
            |------|                           |------|
         o2 ________                           ______o3
                    \                         /           |
                     \        length         /            |
                      ======================= gap         | dy
                     /                       \            |
            ________/                         \_______    |
         o1                                          o4
    ```

                        coupler_straight  coupler_symmetric

    Notes:
        A directional coupler: `coupler_straight` of `length` between two
        `coupler_symmetric` fan-outs. The straight's lower guide is on y=0.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("coupler")
    fan = gf.get_cell(coupler_symmetric)(
        gap=gap,
        dy=dy,
        dx=dx,
        cross_section=cross_section,
        bend=bend,
        allow_min_radius_violation=allow_min_radius_violation,
    )
    right = c << fan
    left = c << fan
    middle = c << gf.get_cell(coupler_straight)(
        length=length, gap=gap, cross_section=cross_section
    )
    left.connect("o2", middle["o1"])
    right.connect("o1", middle["o4"])
    c.add_port("o1", port=left["o3"])
    c.add_port("o2", port=left["o4"])
    c.add_port("o3", port=right["o3"])
    c.add_port("o4", port=right["o4"])
    if "length" in fan.info:
        c.info["path_length"] = 2 * fan.info["length"] + length
    if "min_bend_radius" in fan.info:
        c.info["min_bend_radius"] = fan.info["min_bend_radius"]
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
