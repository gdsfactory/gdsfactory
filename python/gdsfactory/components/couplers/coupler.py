import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["coupler", "coupler_straight", "coupler_symmetric"]


@gf.cell(symbol="coupler")
def coupler_straight(
    length: float = 10.0,
    gap: float = 0.27,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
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
    return cf.coupler_straight(
        length=length, gap=gap, cross_section=cross_section, straight="straight"
    )


@gf.cell(symbol="coupler")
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
    return cf.coupler_symmetric(
        bend=bend,
        gap=gap,
        dy=dy,
        dx=dx,
        cross_section=cross_section,
        allow_min_radius_violation=allow_min_radius_violation,
    )


@gf.cell(symbol="coupler")
def coupler(
    gap: float = 0.236,
    length: float = 20.0,
    dy: float = 4.0,
    dx: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    allow_min_radius_violation: bool = False,
    bend: gt.ComponentSpecOrComponent = "bend_s",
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
    return cf.coupler(
        gap=gap,
        length=length,
        dy=dy,
        dx=dx,
        cross_section=cross_section,
        allow_min_radius_violation=allow_min_radius_violation,
        bend=bend,
        coupler_straight="coupler_straight",
        coupler_symmetric="coupler_symmetric",
    )
