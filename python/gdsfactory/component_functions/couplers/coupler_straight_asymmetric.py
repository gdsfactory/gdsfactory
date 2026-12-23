"""couplers.coupler_straight_asymmetric: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
from gdsfactory.component_functions.tapers._helpers import add_bands, at_width, profile

__all__ = ["coupler_straight_asymmetric"]


def coupler_straight_asymmetric(
    length: float = 10.0,
    gap: float = 0.27,
    width_top: float = 0.5,
    width_bot: float = 1.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Coupler with two parallel straights of different widths.

    Args:
        length: of straight.
        gap: between straights.
        width_top: of top straight.
        width_bot: of bottom straight.
        cross_section: cross_section spec.

    Notes:
        Two straights of different widths, `gap` apart edge to edge, each on
        `cross_section` at its own width.
    """
    c = gf.Component("coupler_straight_asymmetric")
    dy = (width_top + width_bot) / 2 + gap
    wg_top, wg_bot = (at_width(cross_section, w) for w in (width_top, width_bot))
    add_bands(c, wg_bot, 0, length)
    add_bands(c, wg_top, 0, length, dy)
    top, bot = (
        profile(cross_section, w, side_bands=True) for w in (width_top, width_bot)
    )
    c.add_port("o1", 0, 0, 180, bot)
    c.add_port("o2", 0, dy, 180, top)
    c.add_port("o3", length, dy, 0, top)
    c.add_port("o4", length, 0, 0, bot)
    return c
