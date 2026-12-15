"""filters.loop_mirror: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory import routing
from gdsfactory.component_functions.waveguides.straight import straight

__all__ = ["loop_mirror"]


def loop_mirror(
    component: gt.ComponentSpecOrComponent = "mmi1x2",
    bend90: gt.ComponentSpecOrComponent = "bend_euler",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Returns Sagnac loop_mirror.

    Args:
        component: 1x2 splitter.
        bend90: 90 deg bend.
        cross_section: cross_section settings.

    Notes:
        A Sagnac loop mirror: `component`'s two outputs joined by a route of
        `bend90` bends.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("loop_mirror")
    ref = c.add_ref(gf.get_component(component))
    routing.route_single(
        c,
        ref.ports["o3"],
        ref.ports["o2"],
        bend=gf.get_cell(bend90),
        straight=straight,
        cross_section=cross_section,
        radius=10.0,
    )
    c.add_port(name="o1", port=ref.ports["o1"])
    return c
