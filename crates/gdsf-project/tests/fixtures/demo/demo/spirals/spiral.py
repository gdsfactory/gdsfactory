import gdsfactory as gf
from gdsfactory.component_functions.bends.bend_euler import bend_euler
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell
def spiral(
    length=100.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    spacing=3.0,
    n_loops=6,
    bend="bend_euler",
    straight="straight",
):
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
