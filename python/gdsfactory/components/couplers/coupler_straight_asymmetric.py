import gdsfactory as gf
import gdsfactory.component_functions as cf

__all__ = ["coupler_straight_asymmetric"]


@gf.cell(symbol="coupler")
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
    return cf.coupler_straight_asymmetric(
        length=length,
        gap=gap,
        width_top=width_top,
        width_bot=width_bot,
        cross_section=cross_section,
    )
