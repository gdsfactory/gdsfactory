import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["loop_mirror"]


@gf.cell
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
    return cf.loop_mirror(
        component=component,
        bend90=bend90,
        cross_section=cross_section,
        straight=gf.c.straight,
    )
