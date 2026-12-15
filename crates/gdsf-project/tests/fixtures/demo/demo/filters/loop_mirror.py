import gdsfactory as gf
from gdsfactory import routing
from gdsfactory.component_functions.bends.bend_euler import bend_euler
from gdsfactory.component_functions.mmis.mmi1x2 import mmi1x2
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell
def loop_mirror(
    component="mmi1x2",
    bend90="bend_euler",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
    """Returns Sagnac loop_mirror.

    Args:
        component: 1x2 splitter.
        bend90: 90 deg bend.
        cross_section: cross_section settings.

    Notes:
        A Sagnac loop mirror: `component`'s two outputs joined by a route of
        `bend90` bends.
    """
    return cf.loop_mirror(
        component=component, bend90=bend90, cross_section=cross_section
    )
