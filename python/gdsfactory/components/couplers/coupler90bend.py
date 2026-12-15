import gdsfactory as gf
from gdsfactory.component_functions.bends.bend_euler import bend_euler
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="coupler90-bend")
def coupler90bend(
    radius=10.0,
    gap=0.2,
    cross_section_inner: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_outer: gf.cross_section.CrossSectionSpec = "strip",
    bend="bend_euler",
):
    """Returns 2 coupled bends.

    Args:
        radius: um.
        gap: um.
        cross_section_inner: spec inner bend.
        cross_section_outer: spec outer bend.
        bend: for bend.

    ```text
            r   3 4
            |   | |
            |  / /
            | / /
        2____/ /
        1_____/
    ```

    Notes:
        Two concentric 90-degree Euler bends `gap` apart: `o1`/`o4` the outer
        bend's ends, `o2`/`o3` the inner's. gdsfactory9 takes the bend as a
        component; here it is the demo's `bend_euler`.
    """
    return cf.coupler90bend(
        radius=radius,
        gap=gap,
        cross_section_inner=cross_section_inner,
        cross_section_outer=cross_section_outer,
        bend=bend,
    )
