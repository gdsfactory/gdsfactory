import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["spiral"]


@gf.cell
def spiral(
    length: float = 100.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    spacing: float = 3.0,
    n_loops: int = 6,
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    straight: gt.ComponentSpecOrComponent = "straight",
) -> gf.Component:
    """Returns a spiral double (spiral in, and then out).

    Args:
        length: length of the spiral straight section.
        cross_section: cross_section component.
        spacing: spacing between the spiral loops.
        n_loops: number of loops.
        bend: bend component.
        straight: straight component.

    Notes:
        A rectangular spiral of `bend` corners and straights, `spacing`
        apart, with `n_loops` loops.
    """
    return cf.spiral(
        length=length,
        cross_section=cross_section,
        spacing=spacing,
        n_loops=n_loops,
        bend=bend,
        straight=straight,
    )
