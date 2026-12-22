"""couplers.coupler90bend: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.tapers._helpers import core

__all__ = ["coupler90bend"]


def coupler90bend(
    radius: float = 10.0,
    gap: float = 0.2,
    cross_section_inner: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_outer: gf.cross_section.CrossSectionSpec = "strip",
    bend: gt.ComponentSpecOrComponent = "bend_euler",
) -> gf.Component:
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
    cross_section_inner = gf.get_cross_section(cross_section_inner)
    cross_section_outer = gf.get_cross_section(cross_section_outer)
    c = gf.Component("coupler90bend")
    _, inner_width = core(cross_section_inner)
    _, outer_width = core(cross_section_outer)
    spacing = gap + outer_width / 2 + inner_width / 2
    inner = c << gf.get_cell(bend)(radius=radius, cross_section=cross_section_inner)
    outer = c << gf.get_cell(bend)(
        radius=radius + spacing, cross_section=cross_section_outer
    )
    inner.movey(inner["o1"].y + spacing)
    c.add_port("o1", port=outer["o1"])
    c.add_port("o2", port=inner["o1"])
    c.add_port("o3", port=inner["o2"])
    c.add_port("o4", port=outer["o2"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
