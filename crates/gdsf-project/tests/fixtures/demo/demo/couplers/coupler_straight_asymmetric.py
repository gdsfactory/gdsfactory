import gdsfactory as gf
from gdsfactory.component_functions.tapers._helpers import core, profile
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="coupler")
def coupler_straight_asymmetric(
    length=10.0,
    gap=0.27,
    width_top=0.5,
    width_bot=1.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
    """Coupler with two parallel straights of different widths.

    Args:
        length: of straight.
        gap: between straights.
        width_top: of top straight.
        width_bot: of bottom straight.
        cross_section: cross_section spec.

    Notes:
        Two straights of different widths, `gap` apart edge to edge.
    """
    return cf.coupler_straight_asymmetric(
        length=length,
        gap=gap,
        width_top=width_top,
        width_bot=width_bot,
        cross_section=cross_section,
    )
